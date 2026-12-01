from pathlib import Path
p = Path(r"D:\success\AuroraAlign-SP\experiments\phase3_text_grounding.py")
s = p.read_text(encoding="utf-8")
s = s.replace('''def topk_boxes(table, image_id: str, scores: np.ndarray, k: int = 5, iou_thr: float = 0.3):
    from localization.patch_generator import nms

    rows = table.rows(image_id)
    boxes = table.idx.iloc[rows][["xmin", "ymin", "xmax", "ymax"]].to_numpy(float)
    idx = nms(boxes, scores[rows], iou_thr)[:k]
    return boxes[idx], scores[rows][idx]''','''def topk_boxes(table, image_id: str, s_rows: np.ndarray, k: int = 5, iou_thr: float = 0.3):
    """s_rows are the scores of *this image's* candidate rows (no global padding)."""
    from localization.patch_generator import nms

    rows = table.rows(image_id)
    boxes = table.idx.iloc[rows][["xmin", "ymin", "xmax", "ymax"]].to_numpy(float)
    idx = nms(boxes, s_rows, iou_thr)[:k]
    return boxes[idx], s_rows[idx]''')
s = s.replace('''                b1, s1 = topk_boxes(data.hub.table, image_id, np.pad(
                    sc["prompt_Q1_spiral"], (rows_img[0], len(data.hub.table.idx) - rows_img[-1] - 1)))''',
'''                b1, s1 = topk_boxes(data.hub.table, image_id, sc["prompt_Q1_spiral"])''')
s = s.replace('''                    bk, sk = topk_boxes(data.hub.table, image_id, np.pad(
                        v, (rows_img[0], len(data.hub.table.idx) - rows_img[-1] - 1)))''',
'''                    bk, sk = topk_boxes(data.hub.table, image_id, v)''')
s = s.replace('''                        g = heatmap_grid(data.hub.table, image_id, np.pad(
                            sc[k], (rows_img[0], len(data.hub.table.idx) - rows_img[-1] - 1)))''',
'''                        full = np.full(len(data.hub.table.idx), -1e9, np.float32)
                        full[rows_img] = sc[k]
                        g = heatmap_grid(data.hub.table, image_id, full)''')
p.write_text(s, encoding="utf-8")
print("ok")
