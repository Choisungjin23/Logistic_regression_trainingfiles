import argparse
import csv
import os
import sys

try:
    import cv2
    import numpy as np
except Exception as exc:
    print("ERROR: This tool needs OpenCV (cv2) and numpy.", file=sys.stderr)
    print(str(exc), file=sys.stderr)
    sys.exit(1)


def read_csv(csv_path):
    with open(csv_path, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames or []
        rows = list(reader)
    if "label" not in fieldnames:
        fieldnames.append("label")
        for row in rows:
            row["label"] = "-1"
    return fieldnames, rows


def save_csv(csv_path, fieldnames, rows):
    tmp_path = csv_path + ".tmp"
    with open(tmp_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    os.replace(tmp_path, csv_path)


def safe_int(val, fallback=None):
    try:
        if val is None:
            return fallback
        if isinstance(val, int):
            return val
        return int(float(str(val)))
    except Exception:
        return fallback


def is_labeled(label_value):
    v = safe_int(label_value, None)
    return v in (0, 1)


def find_first_unlabeled(rows):
    for i, row in enumerate(rows):
        if not is_labeled(row.get("label", "")):
            return i
    return 0


def make_path(pattern, sample_id, img_dir):
    if os.path.isabs(pattern):
        base = pattern
    else:
        base = os.path.join(img_dir, pattern)
    if "%" in base:
        try:
            return base % sample_id
        except Exception:
            return base
    return base.format(id=sample_id)


def placeholder_image(shape, text):
    h, w = shape
    img = np.zeros((h, w, 3), dtype=np.uint8)
    cv2.putText(img, text, (10, max(20, h // 2)), cv2.FONT_HERSHEY_SIMPLEX,
                0.6, (0, 0, 255), 2, cv2.LINE_AA)
    return img


def load_image(path, fallback_shape):
    img = cv2.imread(path)
    if img is None:
        h, w = fallback_shape
        img = placeholder_image((h, w), "MISSING")
    return img


def resize_to_height(img, height):
    if img.shape[0] == height:
        return img
    scale = height / float(img.shape[0])
    new_w = max(1, int(round(img.shape[1] * scale)))
    return cv2.resize(img, (new_w, height), interpolation=cv2.INTER_AREA)


def add_tag(img, text):
    out = img.copy()
    cv2.putText(out, text, (10, 20), cv2.FONT_HERSHEY_SIMPLEX,
                0.6, (255, 255, 255), 2, cv2.LINE_AA)
    return out


def build_display(seg_img, rgb_img, info_lines):
    seg_img = add_tag(seg_img, "SEG")
    rgb_img = add_tag(rgb_img, "RGB")

    target_h = max(seg_img.shape[0], rgb_img.shape[0])
    seg_img = resize_to_height(seg_img, target_h)
    rgb_img = resize_to_height(rgb_img, target_h)

    combined = np.hstack([seg_img, rgb_img])
    bar_h = max(40, 18 * len(info_lines) + 10)
    bar = np.zeros((bar_h, combined.shape[1], 3), dtype=np.uint8)

    y = 18
    for line in info_lines:
        cv2.putText(bar, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (0, 255, 255), 1, cv2.LINE_AA)
        y += 18

    return np.vstack([combined, bar])


def main():
    parser = argparse.ArgumentParser(
        description="Label occlusion dataset with SEG/RGB side-by-side viewer."
    )
    parser.add_argument("--csv", default="build/occ_dataset/occl_edge_dataset.csv",
                        help="Path to occl_edge_dataset.csv")
    parser.add_argument("--img-dir", default=None,
                        help="Directory containing seg/rgb images")
    parser.add_argument("--seg-pattern", default="seg_%06d.png",
                        help="Filename pattern for seg images (use %06d or {id})")
    parser.add_argument("--rgb-pattern", default="rgb_%06d.png",
                        help="Filename pattern for rgb images (use %06d or {id})")
    parser.add_argument("--start", default=None,
                        help="Start at sample_id or row index")
    parser.add_argument("--window", default="OccDataset Labeler",
                        help="Window title")
    args = parser.parse_args()

    csv_path = args.csv
    if not os.path.exists(csv_path):
        print(f"ERROR: CSV not found: {csv_path}", file=sys.stderr)
        sys.exit(1)

    img_dir = args.img_dir
    if img_dir is None:
        img_dir = os.path.dirname(os.path.abspath(csv_path))
    if not os.path.isdir(img_dir):
        print(f"ERROR: Image directory not found: {img_dir}", file=sys.stderr)
        sys.exit(1)

    fieldnames, rows = read_csv(csv_path)
    if not rows:
        print("ERROR: CSV has no rows.", file=sys.stderr)
        sys.exit(1)

    sample_ids = []
    id_to_index = {}
    for i, row in enumerate(rows):
        sid = safe_int(row.get("sample_id", ""), i)
        sample_ids.append(sid)
        if sid not in id_to_index:
            id_to_index[sid] = i

    idx = find_first_unlabeled(rows)
    if args.start is not None:
        start_val = safe_int(args.start, None)
        if start_val is not None:
            if start_val in id_to_index:
                idx = id_to_index[start_val]
            elif 0 <= start_val < len(rows):
                idx = start_val

    cv2.namedWindow(args.window, cv2.WINDOW_NORMAL)

    while True:
        row = rows[idx]
        sample_id = sample_ids[idx]

        seg_path = make_path(args.seg_pattern, sample_id, img_dir)
        rgb_path = make_path(args.rgb_pattern, sample_id, img_dir)

        seg_img = cv2.imread(seg_path)
        rgb_img = cv2.imread(rgb_path)

        missing_seg = seg_img is None
        missing_rgb = rgb_img is None

        if seg_img is None and rgb_img is None:
            seg_img = placeholder_image((256, 256), "MISSING SEG")
            rgb_img = placeholder_image((256, 256), "MISSING RGB")
        elif seg_img is None:
            h, w = rgb_img.shape[:2]
            seg_img = placeholder_image((h, w), "MISSING SEG")
        elif rgb_img is None:
            h, w = seg_img.shape[:2]
            rgb_img = placeholder_image((h, w), "MISSING RGB")

        label_value = row.get("label", "")
        labeled_count = sum(1 for r in rows if is_labeled(r.get("label", "")))
        unlabeled_count = len(rows) - labeled_count

        info_lines = [
            f"idx {idx + 1}/{len(rows)} | sample_id {sample_id} | label {label_value}",
            f"labeled {labeled_count} | unlabeled {unlabeled_count}",
            "keys: 1=occ 0=non s=skip n/d=next p/a=prev g=goto q=quit",
        ]
        if missing_seg or missing_rgb:
            miss = []
            if missing_seg:
                miss.append("seg")
            if missing_rgb:
                miss.append("rgb")
            info_lines.append("missing: " + ",".join(miss))

        display = build_display(seg_img, rgb_img, info_lines)
        cv2.imshow(args.window, display)

        key = cv2.waitKeyEx(0)
        if key == -1:
            continue

        if key in (27, ord("q"), ord("Q")):
            break

        if key in (ord("1"),):
            row["label"] = "1"
            save_csv(csv_path, fieldnames, rows)
            idx = min(idx + 1, len(rows) - 1)
            continue

        if key in (ord("0"),):
            row["label"] = "0"
            save_csv(csv_path, fieldnames, rows)
            idx = min(idx + 1, len(rows) - 1)
            continue

        if key in (ord("n"), ord("N"), ord("d"), ord("D"), 83):
            idx = min(idx + 1, len(rows) - 1)
            continue

        if key in (ord("p"), ord("P"), ord("a"), ord("A"), 81):
            idx = max(idx - 1, 0)
            continue

        if key in (ord("s"), ord("S")):
            idx = min(idx + 1, len(rows) - 1)
            continue

        if key in (ord("g"), ord("G")):
            cv2.destroyWindow(args.window)
            try:
                raw = input("Go to sample_id or row index: ").strip()
            except EOFError:
                raw = ""
            cv2.namedWindow(args.window, cv2.WINDOW_NORMAL)
            goto_val = safe_int(raw, None)
            if goto_val is None:
                continue
            if goto_val in id_to_index:
                idx = id_to_index[goto_val]
            elif 0 <= goto_val < len(rows):
                idx = goto_val
            continue

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
