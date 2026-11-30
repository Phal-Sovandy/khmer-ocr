from pipeline.reading_order import join_text, reading_order
from pipeline.roi import crop_rectified


class OCRPipeline:
    """Detector and recognizer stay independent; this class only wires them together."""
    def __init__(self, detector, recognizer, rotate_vertical=False):
        self.det, self.rec, self.rot = detector, recognizer, rotate_vertical

    def run(self, img_rgb, detections=None):
        """`detections` lets you inject cached detector output so every recognition model sees
        identical crops (fixed-detector protocol)."""
        dets = detections if detections is not None else self.det.detect(img_rgb)
        order, line_ids = reading_order([d["box"] for d in dets])
        dets = [dets[i] for i in order]
        crops = [crop_rectified(img_rgb, d["box"], self.rot) for d in dets]
        recs = self.rec.recognize(crops) if crops else []
        items = [{"box": d["box"], "det_score": d["score"], "text": t, "rec_conf": c, "line": l}
                 for d, (t, c), l in zip(dets, recs, line_ids)]
        return {"items": items, "text": join_text([i["text"] for i in items], line_ids)}
