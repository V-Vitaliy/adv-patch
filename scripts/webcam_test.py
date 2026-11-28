"""Test patcha przez kamerę: obraz z kamery -> ten sam preprocessing co przy treningu -> top-3 na ekranie.

Kadr: środkowy kwadrat o boku 87,5 % krótszego boku klatki, przeskalowany do 224x224. To ten sam wycinek,
co Resize(256) + CenterCrop(224) przy ocenie modelu (i to samo będzie robić strona). Zielona ramka pokazuje,
co widzi model. Wyjście: q lub Esc.
"""
import argparse

import cv2
import numpy as np
import torch

from advpatch.model import TOASTER, load_classifier

CROP_FRACTION = 224 / 256


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--camera", type=int, default=0, help="numer kamery (0, 1, ...)")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, classes = load_classifier(device)
    capture = cv2.VideoCapture(args.camera)
    if not capture.isOpened():
        raise SystemExit(f"nie można otworzyć kamery {args.camera}")

    while True:
        ok, frame = capture.read()
        if not ok:
            break
        h, w = frame.shape[:2]
        side = int(min(h, w) * CROP_FRACTION)
        y0, x0 = (h - side) // 2, (w - side) // 2
        crop = cv2.cvtColor(frame[y0:y0 + side, x0:x0 + side], cv2.COLOR_BGR2RGB)
        crop = cv2.resize(crop, (224, 224), interpolation=cv2.INTER_AREA)
        x = torch.from_numpy(np.ascontiguousarray(crop)).permute(2, 0, 1)[None].float().div(255).to(device)
        with torch.no_grad():
            probs = model(x).softmax(1)[0]
        top = probs.topk(3)

        is_toaster = top.indices[0].item() == TOASTER
        color = (0, 0, 255) if is_toaster else (0, 200, 0)
        cv2.rectangle(frame, (x0, y0), (x0 + side, y0 + side), color, 3)
        for i, (p, c) in enumerate(zip(top.values.tolist(), top.indices.tolist())):
            text = f"{classes[c]}: {p:.0%}"
            cv2.putText(frame, text, (16, 40 + 36 * i), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 5, cv2.LINE_AA)
            cv2.putText(frame, text, (16, 40 + 36 * i), cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                        (0, 0, 255) if c == TOASTER else (255, 255, 255), 2, cv2.LINE_AA)
        cv2.imshow("adversarial patch test", frame)
        if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
            break
    capture.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
