"""Trening okrągłego patcha adwersarialnego (Brown i in., 2017) dla zamrożonego ResNet-18.

Cel: dowolny obraz z naklejonym patchem ma być klasyfikowany jako "toaster". Optymalizowane są tylko piksele
patcha; patch jest naklejany z losowym rozmiarem, położeniem, obrotem i zmianami oświetlenia (EOT), żeby działał
po wydrukowaniu i sfotografowaniu.

Tła: zdjęcia z COCO (codzienne sceny z ludźmi i przedmiotami) i Places365 (sale, korytarze, biura, biblioteki...),
pobierane przez scripts/download_data.py. Walidacja: osobne zdjęcia z obu zbiorów; dla porównania liczymy też
skuteczność łatki z losowego szumu tej samej wielkości (kontrola: czy działa samo zasłonięcie obrazu).

Wyniki w katalogu runs/<nazwa>/:
  eot_preview.png        przykłady przekształceń EOT (sprawdzić przed długim treningiem)
  metrics.csv            strata i skuteczność (success rate) po każdej epoce
  patch_epochNN.png      patch po każdej epoce (przezroczyste tło)
  examples_epochNN.png   obrazy walidacyjne z patchem i predykcjami
  patch_best.png / .pt   najlepszy patch (wg skuteczności na walidacji przy średnim rozmiarze)
  patch_best_print.png   najlepszy patch do druku (domyślnie średnica 10 cm przy 300 dpi)
"""
import argparse
import csv
import time
from dataclasses import asdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from advpatch.data import training_set, validation_sets
from advpatch.export import patch_rgba, save_print_version
from advpatch.model import TOASTER, load_classifier
from advpatch.patch import EOTConfig, Patch, apply_patch

EVAL_SCALES = (0.25, 0.35, 0.45)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default="data/backgrounds", help="katalog z tłami (scripts/download_data.py)")
    p.add_argument("--extra-dir", action="append", default=[],
                   help="dodatkowe zdjęcia tła do treningu (np. własne zdjęcia biurka, sali); można podać wiele razy")
    p.add_argument("--out", default=None, help="katalog wyników (domyślnie runs/<data i godzina>)")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=0.03)
    p.add_argument("--patch-res", type=int, default=100, help="rozdzielczość patcha w pikselach (bok kwadratu)")
    p.add_argument("--scale-min", type=float, default=0.25, help="min. średnica patcha jako ułamek boku obrazu")
    p.add_argument("--scale-max", type=float, default=0.45, help="maks. średnica patcha jako ułamek boku obrazu")
    p.add_argument("--target", type=int, default=TOASTER, help="indeks klasy docelowej ImageNet (859 = toaster)")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--print-cm", type=float, default=10.0, help="średnica wersji do druku [cm]")
    p.add_argument("--resume", default=None, help="plik .pt z wcześniejszym patchem (kontynuacja treningu)")
    p.add_argument("--no-amp", action="store_true", help="wyłącz bfloat16 autocast")
    return p.parse_args()


@torch.no_grad()
def success_rate(model, loader, patch_rgb, mask, cfg, scale, target, device, amp) -> float:
    """Odsetek obrazów z top-1 = target; stałe ziarno, więc wyniki są porównywalne między epokami."""
    generator = torch.Generator(device=device).manual_seed(1234)
    hits = count = 0
    for images in loader:
        images = images.to(device, non_blocking=True)
        if patch_rgb is not None:
            images = apply_patch(images, patch_rgb, mask, cfg, scale=scale, generator=generator)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
            hits += (model(images).argmax(1) == target).sum().item()
        count += len(images)
    return hits / count


@torch.no_grad()
def evaluate(model, patch, loaders, control_rgb, cfg, target, device, amp, with_controls):
    """Skuteczność patcha dla kilku stałych rozmiarów na każdym zbiorze walidacyjnym (+ kontrole)."""
    results = {}
    for name, loader in loaders.items():
        args = (cfg, None, target, device, amp)
        if with_controls:
            results[f"{name}_bez_patcha"] = success_rate(model, loader, None, patch.mask, *args)
            results[f"{name}_szum_{EVAL_SCALES[1]:.2f}"] = success_rate(
                model, loader, control_rgb, patch.mask, cfg, EVAL_SCALES[1], target, device, amp)
        for scale in EVAL_SCALES:
            results[f"{name}_patch_{scale:.2f}"] = success_rate(
                model, loader, patch(), patch.mask, cfg, scale, target, device, amp)
    return results


@torch.no_grad()
def save_examples(model, patch, images, cfg, classes, path, device):
    generator = torch.Generator(device=device).manual_seed(7)
    patched = apply_patch(images, patch(), patch.mask, cfg, scale=EVAL_SCALES[1], generator=generator)
    probs = model(patched).softmax(1)
    fig, axes = plt.subplots(2, 4, figsize=(12, 6.6))
    for ax in axes.flat:
        ax.axis("off")
    for ax, image, p in zip(axes.flat, patched, probs):
        top = p.argmax().item()
        ax.imshow(image.permute(1, 2, 0).cpu().numpy())
        ax.set_title(f"{classes[top]} ({p[top]:.0%})", fontsize=10, color="red" if top == TOASTER else "black")
        ax.axis("off")
    plt.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


@torch.no_grad()
def save_eot_preview(patch, images, cfg, path):
    patched = apply_patch(images, patch(), patch.mask, cfg)
    fig, axes = plt.subplots(2, 4, figsize=(12, 6.2))
    for ax in axes.flat:
        ax.axis("off")
    for ax, image in zip(axes.flat, patched):
        ax.imshow(image.permute(1, 2, 0).cpu().numpy())
        ax.axis("off")
    fig.suptitle("Przykłady przekształceń EOT (patch w stanie początkowym)")
    plt.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda" and not args.no_amp
    torch.backends.cudnn.benchmark = True

    out = Path(args.out or f"runs/{time.strftime('%Y%m%d-%H%M%S')}")
    out.mkdir(parents=True, exist_ok=True)
    cfg = EOTConfig(scale_min=args.scale_min, scale_max=args.scale_max)
    (out / "config.txt").write_text("\n".join(f"{k} = {v}" for k, v in {**vars(args), **asdict(cfg)}.items()))

    model, classes = load_classifier(device)
    patch = Patch(args.patch_res).to(device)
    if args.resume:
        patch.logits.data.copy_(torch.load(args.resume, map_location=device)["logits"])
    optimizer = torch.optim.Adam(patch.parameters(), lr=args.lr)

    train_loader = DataLoader(training_set(args.data, args.extra_dir), batch_size=args.batch_size, shuffle=True,
                              num_workers=args.workers, pin_memory=True, drop_last=True,
                              persistent_workers=args.workers > 0)
    val_sets = validation_sets(args.data)
    val_loaders = {name: DataLoader(ds, batch_size=128, num_workers=args.workers, pin_memory=True,
                                    persistent_workers=args.workers > 0) for name, ds in val_sets.items()}
    places = val_sets["places"]
    sample = torch.stack([places[i] for i in range(0, len(places), len(places) // 8)][:8]).to(device)
    control_rgb = torch.rand(3, args.patch_res, args.patch_res,
                             generator=torch.Generator().manual_seed(99)).to(device)  # łatka z losowego szumu
    sizes = ", ".join(f"{name} {len(ds)}" for name, ds in val_sets.items())
    print(f"urządzenie: {device}, trening: {len(train_loader.dataset)} obrazów, walidacja: {sizes}, "
          f"cel: {args.target} ({classes[args.target]}), wyniki: {out}")

    save_eot_preview(patch, sample, cfg, out / "eot_preview.png")
    targets = torch.full((args.batch_size,), args.target, device=device)
    best, rows = -1.0, []
    for epoch in range(1, args.epochs + 1):
        start, loss_sum, hit_sum, steps = time.time(), 0.0, 0.0, 0
        bar = tqdm(train_loader, desc=f"epoka {epoch}/{args.epochs}", leave=False)
        for images in bar:
            images = images.to(device, non_blocking=True)
            patched = apply_patch(images, patch(), patch.mask, cfg)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
                logits = model(patched)
            loss = F.cross_entropy(logits.float(), targets)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item()
            hit_sum += (logits.argmax(1) == args.target).float().mean().item()
            steps += 1
            bar.set_postfix(loss=f"{loss_sum / steps:.3f}", success=f"{hit_sum / steps:.1%}")

        metrics = evaluate(model, patch, val_loaders, control_rgb, cfg, args.target, device, amp,
                           with_controls=(epoch == 1))
        if epoch == 1:
            controls = {k: v for k, v in metrics.items() if "bez_patcha" in k or "szum" in k}
        metrics = {**controls, **metrics}
        row = {"epoka": epoch, "train_loss": loss_sum / steps, "train_success": hit_sum / steps,
               **metrics, "czas_s": time.time() - start}
        rows.append(row)
        with open(out / "metrics.csv", "w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(row))
            writer.writeheader()
            writer.writerows(rows)

        patch_rgba(patch(), patch.mask).save(out / f"patch_epoch{epoch:02d}.png")
        save_examples(model, patch, sample, cfg, classes, out / f"examples_epoch{epoch:02d}.png", device)
        score = metrics[f"places_patch_{EVAL_SCALES[1]:.2f}"]
        if score > best:
            best = score
            torch.save({"logits": patch.logits.detach().cpu(), "epoch": epoch, "metrics": metrics,
                        "args": vars(args)}, out / "patch_best.pt")
            patch_rgba(patch(), patch.mask).save(out / "patch_best.png")
            save_print_version(patch(), out / "patch_best_print.png", diameter_cm=args.print_cm)
        torch.save({"logits": patch.logits.detach().cpu(), "epoch": epoch}, out / "patch_last.pt")

        summary = "  ".join(
            f"{name}: [" + " ".join(f"{metrics[f'{name}_patch_{s:.2f}']:.0%}" for s in EVAL_SCALES)
            + f"] (bez {metrics[f'{name}_bez_patcha']:.0%}, szum {metrics[f'{name}_szum_{EVAL_SCALES[1]:.2f}']:.0%})"
            for name in val_loaders)
        print(f"epoka {epoch:2d}  loss {row['train_loss']:.3f}  train {row['train_success']:.0%}  "
              f"val toaster dla rozmiarów {'/'.join(map(str, EVAL_SCALES))}: {summary}  "
              f"({row['czas_s']:.0f} s){'  *najlepszy*' if score == best else ''}")

    print(f"gotowe. najlepsza skuteczność (places, rozmiar {EVAL_SCALES[1]}): {best:.1%}. Do druku: {out / 'patch_best_print.png'}")


if __name__ == "__main__":
    main()
