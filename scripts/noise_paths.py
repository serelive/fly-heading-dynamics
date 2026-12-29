"""Shared locations for the fly noise study. Run scripts from the project root."""

from pathlib import Path

ROOT = Path("outputs/noise_fly")
SLIDES = Path("01_课堂汇报")
REPORTS = Path("02_研究报告")
FIGURES = Path("03_图表与素材")
TABLES = Path("04_分析表格")
SIMULATIONS = Path("05_仿真数据")


def table_folder(stem):
    if stem.startswith("return_"):
        topic = stem.removeprefix("return_")
        if topic.startswith(("nested", "persistence", "temporal_null")):
            return "02_误差持续性"
        if topic.startswith(("cue", "visual", "perturb", "two_color", "author_check")):
            return "03_视觉与独立实验"
        if topic.startswith(("readout", "endpoint", "calibration", "observation", "near_frame")):
            return "04_读出与校正"
        if topic.startswith(
            ("coordinate", "retention", "same_phase", "symmetric", "replay", "aligned")
        ):
            return "05_模型与回放"
        return "01_往返运动"
    if stem.startswith(
        ("course_", "coherence", "split_coherence", "balanced_bits", "verify_spectrum")
    ):
        return "06_频谱与信息论"
    if stem.startswith(("network", "model_", "unlock", "surrogate")):
        return "05_模型与回放"
    if stem.startswith(("rest_", "static", "behavior", "forward", "roi", "verify_behavior")):
        return "07_行为与静止漂移"
    if stem.startswith(
        ("trial_gain", "local_", "direction", "nonlinear", "verify_harmonics", "transfer")
    ):
        return "08_增益与转向"
    return "09_匹配与验证"


def relative_path(name):
    """Map a study filename or seed folder to the same location for reads and writes."""
    path = Path(name)
    if path.is_absolute():
        return path
    if path.parts[0].startswith("seed_") or path.name in {"network.csv", "network_test.csv"}:
        return SIMULATIONS / path
    suffix = path.suffix.lower()
    if suffix == ".npz":
        return SIMULATIONS / path
    if suffix == ".csv":
        return TABLES / table_folder(path.stem) / path
    if path.name == "果蝇朝向误差与噪声.pptx":
        return SLIDES / "历史版本" / path
    if suffix in {".ppt", ".pptx", ".ppsx"} or (
        suffix == ".pdf" and path.stem.startswith("果蝇朝向误差与噪声")
    ):
        return SLIDES / path
    if suffix in {".pdf", ".docx", ".doc", ".md"}:
        return REPORTS / path
    if suffix in {".jpg", ".jpeg"} and "-Fig" in path.stem:
        return FIGURES / "论文原图" / path
    if suffix in {".png", ".jpg", ".jpeg", ".svg", ".tif", ".tiff"}:
        return FIGURES / path
    return Path("06_其他") / path


def output_path(name, root=ROOT):
    path = root / relative_path(name)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def input_path(name, root=ROOT):
    """Older copies of the study stored all files directly under root."""
    path = root / relative_path(name)
    legacy = root / name
    if not path.exists() and legacy.is_file():
        return legacy
    return path
