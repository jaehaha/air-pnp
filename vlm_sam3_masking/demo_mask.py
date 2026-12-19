#!/usr/bin/env python3
"""VLM + SAM3 물체 마스킹 데모.

흐름:  물체 이름 ──VLM──▶ SAM3 검색어 2~3개 ──SAM3──▶ 마스크/박스 ──(영상이면) Tracker──▶ 프레임별 마스크

사용법:
    # 이미지 1장
    python demo_mask.py --image scene.jpg --object "yellow cube"

    # 영상: 물체가 처음 잡히는 프레임에서 검출 → 이후는 추적
    python demo_mask.py --video scene.mp4 --object "yellow cube"

    # VLM 없이 검색어를 직접 줌 (VLM 서버 없어도 됨)
    python demo_mask.py --image scene.jpg --object "yellow cube" --query "yellow cube" "small yellow block"

출력 (--out-dir, 기본 ./out):
    이미지: <이름>_overlay.png (마스크+박스 그림), <이름>_mask.png (흰색=물체)
    영상  : <이름>_overlay.mp4, --save-masks 주면 masks/<프레임번호>.png
"""

import argparse
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from dotenv import load_dotenv  # noqa: E402

load_dotenv(os.path.join(HERE, ".env"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from sam3_pipeline import Sam3Pipeline, draw_overlay  # noqa: E402


def make_queries(args, rgb):
    """검색어 결정. --query > --no-vlm(물체 이름 그대로) > VLM 생성. (queries, vlm) 반환."""
    if args.query:
        print(f"[query] 직접 지정: {args.query}")
        return args.query, None
    if args.no_vlm:
        print(f"[query] VLM 끔 → 물체 이름 그대로: [{args.object}]")
        return [args.object], None

    from client import VLMClient

    vlm = VLMClient()
    t0 = time.time()
    try:
        dq = vlm._generate_single_sam3_query(args.object, [rgb], thinking_budget=0)
        print(f"[query] VLM ({time.time() - t0:.1f}s): {dq.query}")
        return dq.query, vlm
    except Exception as e:
        print(f"[query] VLM 실패 ({e}) → 물체 이름 그대로 사용")
        return [args.object], None


def detect(pipe, rgb, queries, args, vlm):
    """SAM3 검출. 실패하면 VLM 에게 '이 검색어들은 실패했다'고 알려주고 한 번 더 시도."""
    best = pipe.detect_best(rgb, queries, args.conf)
    if best is None and vlm is not None:
        try:
            dq = vlm._generate_single_sam3_query_retry(args.object, queries, [rgb], 0)
            print(f"[query] 검출 실패 → VLM 재생성: {dq.query}")
            best = pipe.detect_best(rgb, dq.query, args.conf)
            if best is not None:
                queries[:] = dq.query  # 이후 프레임에서도 새 검색어 사용
        except Exception as e:
            print(f"[query] 재생성 실패: {e}")
    return best


def to_bool_mask(mask, hw):
    if mask is None:
        return None
    m = np.asarray(mask).squeeze() > 0.5
    if m.shape != hw:
        m = cv2.resize(m.astype(np.uint8), (hw[1], hw[0]), interpolation=cv2.INTER_NEAREST) > 0
    return m


def run_image(args):
    bgr = cv2.imread(args.image)
    if bgr is None:
        sys.exit(f"이미지를 못 읽음: {args.image}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    queries, vlm = make_queries(args, rgb)
    pipe = Sam3Pipeline(lazy_tracker=True)  # 이미지 1장은 tracker 불필요

    t0 = time.time()
    best = detect(pipe, rgb, queries, args, vlm)
    print(f"[sam3] {time.time() - t0:.2f}s")
    if best is None:
        print("[result] 못 찾음")
        return

    mask = to_bool_mask(best["mask"], rgb.shape[:2])
    print(f"[result] query='{best['query']}' conf={best['conf']:.3f} bbox={best['bbox']} "
          f"mask_px={int(mask.sum()) if mask is not None else 0}")

    stem = os.path.splitext(os.path.basename(args.image))[0]
    overlay = draw_overlay(rgb, mask, best["bbox"])
    cv2.imwrite(os.path.join(args.out_dir, f"{stem}_overlay.png"), cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
    if mask is not None:
        cv2.imwrite(os.path.join(args.out_dir, f"{stem}_mask.png"), mask.astype(np.uint8) * 255)
    print(f"[save] {args.out_dir}/{stem}_overlay.png, {stem}_mask.png")


def run_video(args):
    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        sys.exit(f"영상을 못 읽음: {args.video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 10.0

    stem = os.path.splitext(os.path.basename(args.video))[0]
    out_path = os.path.join(args.out_dir, f"{stem}_overlay.mp4")
    mask_dir = os.path.join(args.out_dir, "masks")
    if args.save_masks:
        os.makedirs(mask_dir, exist_ok=True)

    pipe = Sam3Pipeline()
    key = "cam0"  # 카메라 여러 대면 카메라별로 키를 따로 (예: "high_cube", "wrist_cube")
    queries, vlm, writer = None, None, None
    n, n_found, t_track = 0, 0, 0.0

    while True:
        ok, bgr = cap.read()
        if not ok or (args.max_frames and n >= args.max_frames):
            break
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if writer is None:
            h, w = rgb.shape[:2]
            writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        if queries is None:
            queries, vlm = make_queries(args, rgb)  # 검색어는 첫 프레임 기준으로 한 번만

        mask, bbox, status = None, None, ""
        if not pipe.tracking_active(key):
            # 아직 못 잡았으면 매 프레임 검출 시도 (늦게 나타나는 물체 대응)
            best = detect(pipe, rgb, queries, args, vlm) if n % args.redetect_every == 0 else None
            if best is not None:
                pipe.init_tracking(key, rgb, best["bbox"])
                mask, bbox, status = to_bool_mask(best["mask"], rgb.shape[:2]), best["bbox"], "detect"
                print(f"[frame {n}] 검출 conf={best['conf']:.3f} bbox={bbox} → tracker 시작")
        else:
            t0 = time.time()
            r = pipe.track_frame(key, rgb)
            t_track += time.time() - t0
            if not r["lost"]:
                mask, bbox, status = r["mask"], r["bbox"], "track"
            else:
                status = "recovering" if r["recovering"] else "lost"

        if mask is not None:
            n_found += 1
        vis = draw_overlay(rgb, mask, bbox)
        cv2.putText(vis, f"{n} {status}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        writer.write(cv2.cvtColor(vis, cv2.COLOR_RGB2BGR))
        if args.save_masks:
            m = mask if mask is not None else np.zeros(rgb.shape[:2], bool)
            cv2.imwrite(os.path.join(mask_dir, f"{n:06d}.png"), m.astype(np.uint8) * 255)
        n += 1

    cap.release()
    if writer is not None:
        writer.release()
    print(f"[result] {n} 프레임 중 {n_found} 프레임 마스크 있음, 추적 평균 "
          f"{1000 * t_track / max(1, n - 1):.0f} ms/frame")
    print(f"[save] {out_path}" + (f", {mask_dir}/" if args.save_masks else ""))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--image", help="입력 이미지 경로")
    src.add_argument("--video", help="입력 영상 경로")
    ap.add_argument("--object", required=True, help='찾을 물체 이름 (예: "yellow cube")')
    ap.add_argument("--query", nargs="+", help="SAM3 검색어 직접 지정 (주면 VLM 안 씀)")
    ap.add_argument("--no-vlm", action="store_true", help="VLM 안 쓰고 물체 이름을 그대로 검색어로")
    ap.add_argument("--conf", type=float, default=0.5, help="SAM3 confidence 문턱 (기본 0.5, 0.5 미만은 효과 없음)")
    ap.add_argument("--out-dir", default="out", help="출력 폴더 (기본 ./out)")
    ap.add_argument("--save-masks", action="store_true", help="영상: 프레임별 마스크 png 저장")
    ap.add_argument("--redetect-every", type=int, default=1, help="영상: 못 잡았을 때 몇 프레임마다 검출 재시도")
    ap.add_argument("--max-frames", type=int, default=0, help="영상: 앞에서부터 N 프레임만 (0=전부)")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    if args.image:
        run_image(args)
    else:
        run_video(args)


if __name__ == "__main__":
    main()
