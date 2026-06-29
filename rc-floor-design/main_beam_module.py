# main_beam_module.py
# 主梁计算模块
# 功能：四跨等跨连续主梁，三分点集中荷载，移动集中荷载系数表插值 + 活载组合枚举

import math
from itertools import product

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from matplotlib import font_manager

try:
    from state_manager import get_project_data, get_load_data, get_material_data, get_factor_data
except Exception:
    def get_project_data():
        return {
            "group_name": "演示组",
            "L1_m": 24.0,
            "L2_m": 30.0,
            "column_grid_m": 6.0,
            "slab_thickness_mm": 90,
            "secondary_beam_b_mm": 200,
            "secondary_beam_h_mm": 500,
            "main_beam_b_mm": 300,
            "main_beam_h_mm": 600,
            "column_size_mm": 350,
            "wall_thickness_mm": 370,
            "beam_bearing_length_mm": 240,
            "beam_cover_mm": 30,
        }

    def get_load_data():
        return {
            "rc_unit_weight_kN_m3": 25.0,
            "terrazzo_load_kN_m2": 0.65,
            "plaster_unit_weight_kN_m3": 17.0,
            "plaster_thickness_m": 0.015,
            "live_load_kN_m2": 4.0,
        }

    def get_material_data():
        return {
            "fc_N_mm2": 9.6,
            "ft_N_mm2": 1.10,
            "beam_main_rebar_fy_N_mm2": 300.0,
            "stirrup_fyv_N_mm2": 270.0,
        }

    def get_factor_data():
        return {
            "gamma0": 1.0,
            "gammaG_unfavorable": 1.05,
            "gammaQ_general": 1.20,
        }


# ============================================================
# 0. Matplotlib 中文字体
# ============================================================


def setup_chinese_font():
    candidate_fonts = [
        "SimHei",
        "Microsoft YaHei",
        "Noto Sans CJK SC",
        "Noto Sans CJK JP",
        "Arial Unicode MS",
        "WenQuanYi Micro Hei",
        "DejaVu Sans",
    ]
    available_fonts = {f.name for f in font_manager.fontManager.ttflist}
    for name in candidate_fonts:
        if name in available_fonts:
            plt.rcParams["font.sans-serif"] = [name]
            break
    plt.rcParams["axes.unicode_minus"] = False


setup_chinese_font()


# ============================================================
# 1. 系数表：四跨梁，一个移动集中荷载
# ============================================================

HALF_ALPHA_TABLE = {
    "A":  {"2": 0, "4": 0, "5": 0, "6": 0, "8": 0, "B": 0, "12": 0, "14": 0, "15": 0, "16": 0, "18": 0, "C": 0},
    "2":  {"2": 0.1497, "4": 0.0994, "5": 0.0743, "6": 0.0491, "8": -0.0011, "B": -0.0514, "12": -0.0384, "14": -0.0254, "15": -0.0189, "16": -0.0123, "18": 0.0007, "C": 0.0137},
    "4":  {"2": 0.1020, "4": 0.2040, "5": 0.1550, "6": 0.1060, "8": 0.0080, "B": -0.0900, "12": -0.0672, "14": -0.0444, "15": -0.0330, "16": -0.0216, "18": 0.0012, "C": 0.0240},
    "5":  {"2": 0.0799, "4": 0.1598, "5": 0.1998, "6": 0.1397, "8": 0.0196, "B": -0.1004, "12": -0.0750, "14": -0.0496, "15": -0.0368, "16": -0.0241, "18": 0.0013, "C": 0.0268},
    "6":  {"2": 0.0594, "4": 0.1189, "5": 0.1486, "6": 0.1783, "8": 0.0377, "B": -0.1029, "12": -0.0768, "14": -0.0507, "15": -0.0377, "16": -0.0247, "18": 0.0014, "C": 0.0274},
    "8":  {"2": 0.0246, "4": 0.0491, "5": 0.0614, "6": 0.0737, "8": 0.0983, "B": -0.0771, "12": -0.0576, "14": -0.0381, "15": -0.0283, "16": -0.0185, "18": 0.0010, "C": 0.0206},
    "B":  {"2": 0, "4": 0, "5": 0, "6": 0, "8": 0, "B": 0, "12": 0, "14": 0, "15": 0, "16": 0, "18": 0, "C": 0},
    "12": {"2": -0.0127, "4": -0.0254, "5": -0.0317, "6": -0.0381, "8": -0.0507, "B": -0.0634, "12": 0.1024, "14": 0.0682, "15": 0.0511, "16": 0.0341, "18": -0.0001, "C": -0.0343},
    "14": {"2": -0.0158, "4": -0.0315, "5": -0.0394, "6": -0.0473, "8": -0.0631, "B": -0.0789, "12": 0.0432, "14": 0.1653, "15": 0.1263, "16": 0.0873, "18": 0.0094, "C": -0.0686},
    "15": {"2": -0.0147, "4": -0.0295, "5": -0.0368, "6": -0.0442, "8": -0.0589, "B": -0.0737, "12": 0.0250, "14": 0.1237, "15": 0.1730, "16": 0.1223, "18": 0.0210, "C": -0.0804},
    "16": {"2": -0.0125, "4": -0.0250, "5": -0.0313, "6": -0.0375, "8": -0.0501, "B": -0.0626, "12": 0.0128, "14": 0.0882, "15": 0.1259, "16": 0.1635, "18": 0.0389, "C": -0.0857},
    "18": {"2": -0.0062, "4": -0.0123, "5": -0.0154, "6": -0.0185, "8": -0.0247, "B": -0.0309, "12": 0.0016, "14": 0.0341, "15": 0.0503, "16": 0.0665, "18": 0.0990, "C": -0.0686},
    "C":  {"2": 0, "4": 0, "5": 0, "6": 0, "8": 0, "B": 0, "12": 0, "14": 0, "15": 0, "16": 0, "18": 0, "C": 0},
    "22": {"2": 0.0034, "4": 0.0069, "5": 0.0086, "6": 0.0103, "8": 0.0137, "B": 0.0171, "12": 0, "14": -0.0171, "15": -0.0257, "16": -0.0343, "18": -0.0514, "C": -0.0685},
    "24": {"2": 0.0043, "4": 0.0086, "5": 0.0107, "6": 0.0129, "8": 0.0171, "B": 0.0214, "12": 0, "14": -0.0214, "15": -0.0321, "16": -0.0429, "18": -0.0643, "C": -0.0857},
    "25": {"2": 0.0040, "4": 0.0080, "5": 0.0101, "6": 0.0121, "8": 0.0161, "B": 0.0201, "12": 0, "14": -0.0201, "15": -0.0301, "16": -0.0402, "18": -0.0603, "C": -0.0804},
    "26": {"2": 0.0034, "4": 0.0069, "5": 0.0086, "6": 0.0103, "8": 0.0137, "B": 0.0171, "12": 0, "14": -0.0171, "15": -0.0257, "16": -0.0343, "18": -0.0514, "C": -0.0686},
    "28": {"2": 0.0017, "4": 0.0034, "5": 0.0043, "6": 0.0051, "8": 0.0069, "B": 0.0086, "12": 0, "14": -0.0086, "15": -0.0129, "16": -0.0171, "18": -0.0257, "C": -0.0343},
    "D":  {"2": 0, "4": 0, "5": 0, "6": 0, "8": 0, "B": 0, "12": 0, "14": 0, "15": 0, "16": 0, "18": 0, "C": 0},
    "32": {"2": -0.0010, "4": -0.0021, "5": -0.0026, "6": -0.0031, "8": -0.0041, "B": -0.0051, "12": 0, "14": 0.0051, "15": 0.0077, "16": 0.0103, "18": 0.0154, "C": 0.0206},
    "34": {"2": -0.0014, "4": -0.0027, "5": -0.0034, "6": -0.0041, "8": -0.0055, "B": -0.0069, "12": 0, "14": 0.0069, "15": 0.0103, "16": 0.0137, "18": 0.0206, "C": 0.0274},
    "35": {"2": -0.0013, "4": -0.0027, "5": -0.0033, "6": -0.0040, "8": -0.0054, "B": -0.0067, "12": 0, "14": 0.0067, "15": 0.0100, "16": 0.0134, "18": 0.0201, "C": 0.0268},
    "36": {"2": -0.0012, "4": -0.0024, "5": -0.0030, "6": -0.0036, "8": -0.0048, "B": -0.0060, "12": 0, "14": 0.0060, "15": 0.0090, "16": 0.0120, "18": 0.0180, "C": 0.0240},
    "38": {"2": -0.0007, "4": -0.0014, "5": -0.0017, "6": -0.0021, "8": -0.0027, "B": -0.0034, "12": 0, "14": 0.0034, "15": 0.0051, "16": 0.0069, "18": 0.0103, "C": 0.0137},
    "E":  {"2": 0, "4": 0, "5": 0, "6": 0, "8": 0, "B": 0, "12": 0, "14": 0, "15": 0, "16": 0, "18": 0, "C": 0},
}

HALF_BETA_TABLE = {
    "A":  {"VA": 1.0000, "VB_left": 0, "VB_right": 0, "VC_left": 0, "VC_right": 0},
    "2":  {"VA": 0.7486, "VB_left": -0.2514, "VB_right": 0.0652, "VC_left": 0.0652, "VC_right": -0.0171},
    "4":  {"VA": 0.5100, "VB_left": -0.4900, "VB_right": 0.1140, "VC_left": 0.1140, "VC_right": -0.0300},
    "5":  {"VA": 0.3996, "VB_left": -0.6004, "VB_right": 0.1273, "VC_left": 0.1273, "VC_right": -0.0334},
    "6":  {"VA": 0.2971, "VB_left": -0.7029, "VB_right": 0.1303, "VC_left": 0.1303, "VC_right": -0.0343},
    "8":  {"VA": 0.1229, "VB_left": -0.8771, "VB_right": 0.0977, "VC_left": 0.0977, "VC_right": -0.0257},
    "B":  {"VA": 0, "VB_left": 0, "VB_right": 0, "VC_left": 0, "VC_right": 0},
    "12": {"VA": -0.0634, "VB_left": -0.0634, "VB_right": 0.8291, "VC_left": -0.1709, "VC_right": 0.0428},
    "14": {"VA": -0.0789, "VB_left": -0.0789, "VB_right": 0.6103, "VC_left": -0.3897, "VC_right": 0.0863},
    "15": {"VA": -0.0737, "VB_left": -0.0737, "VB_right": 0.4933, "VC_left": -0.5067, "VC_right": 0.1005},
    "16": {"VA": -0.0626, "VB_left": -0.0626, "VB_right": 0.3769, "VC_left": -0.6231, "VC_right": 0.1072},
    "18": {"VA": -0.0309, "VB_left": -0.0309, "VB_right": 0.1623, "VC_left": -0.8377, "VC_right": 0.0867},
    "C":  {"VA": 0, "VB_left": 0, "VB_right": 0, "VC_left": 0, "VC_right": 0},
    "22": {"VA": 0.0171, "VB_left": 0.0171, "VB_right": -0.0857, "VC_left": -0.0857, "VC_right": 0.8377},
    "24": {"VA": 0.0214, "VB_left": 0.0214, "VB_right": -0.1072, "VC_left": -0.1072, "VC_right": 0.6231},
    "25": {"VA": 0.0201, "VB_left": 0.0201, "VB_right": -0.1005, "VC_left": -0.1005, "VC_right": 0.5067},
    "26": {"VA": 0.0171, "VB_left": 0.0171, "VB_right": -0.0857, "VC_left": -0.0857, "VC_right": 0.3897},
    "28": {"VA": 0.0086, "VB_left": 0.0086, "VB_right": -0.0429, "VC_left": -0.0429, "VC_right": 0.1708},
    "D":  {"VA": 0, "VB_left": 0, "VB_right": 0, "VC_left": 0, "VC_right": 0},
    "32": {"VA": -0.0051, "VB_left": -0.0051, "VB_right": 0.0257, "VC_left": 0.0257, "VC_right": -0.0977},
    "34": {"VA": -0.0069, "VB_left": -0.0069, "VB_right": 0.0343, "VC_left": 0.0343, "VC_right": -0.1303},
    "35": {"VA": -0.0067, "VB_left": -0.0067, "VB_right": 0.0335, "VC_left": 0.0335, "VC_right": -0.1272},
    "36": {"VA": -0.0060, "VB_left": -0.0060, "VB_right": 0.0300, "VC_left": 0.0300, "VC_right": -0.1140},
    "38": {"VA": -0.0034, "VB_left": -0.0034, "VB_right": 0.0171, "VC_left": 0.0171, "VC_right": -0.0652},
    "E":  {"VA": 0, "VB_left": 0, "VB_right": 0, "VC_left": 0, "VC_right": 0},
}

MIRROR_SECTION = {
    "A": "E", "2": "38", "4": "36", "5": "35", "6": "34", "8": "32", "B": "D",
    "12": "28", "14": "26", "15": "25", "16": "24", "18": "22", "C": "C",
    "22": "18", "24": "16", "25": "15", "26": "14", "28": "12", "D": "B",
    "32": "8", "34": "6", "35": "5", "36": "4", "38": "2", "E": "A",
}

SHEAR_MIRROR = {
    "VA": "VE",
    "VB_left": "VD_right",
    "VB_right": "VD_left",
    "VC_left": "VC_right",
    "VC_right": "VC_left",
    "VD_left": "VB_right",
    "VD_right": "VB_left",
    "VE": "VA",
}

MOMENT_SECTIONS_FULL = [
    "2", "4", "5", "6", "8", "B",
    "12", "14", "15", "16", "18", "C",
    "22", "24", "25", "26", "28", "D",
    "32", "34", "35", "36", "38",
]

MOMENT_DESIGN_SECTIONS = {
    "边跨中1": "5",
    "支座B": "B",
    "中间跨中2": "15",
    "支座C": "C",
    "中间跨中3": "25",
    "支座D": "D",
    "边跨中4": "35",
}

SHEAR_SECTIONS_FULL = ["VA", "VB_left", "VB_right", "VC_left", "VC_right", "VD_left", "VD_right", "VE"]
SHEAR_NAME_CN = {
    "VA": "A",
    "VB_left": "B左",
    "VB_right": "B右",
    "VC_left": "C左",
    "VC_right": "C右",
    "VD_left": "D左",
    "VD_right": "D右",
    "VE": "E",
}

LOAD_INTERPOLATIONS = [
    ("P1", "第1跨1/3", "2", "4", 2 / 3),
    ("P2", "第1跨2/3", "6", "8", 1 / 3),
    ("P3", "第2跨1/3", "12", "14", 2 / 3),
    ("P4", "第2跨2/3", "16", "18", 1 / 3),
    ("P5", "第3跨1/3", "22", "24", 2 / 3),
    ("P6", "第3跨2/3", "26", "28", 1 / 3),
    ("P7", "第4跨1/3", "32", "34", 2 / 3),
    ("P8", "第4跨2/3", "36", "38", 1 / 3),
]


# ============================================================
# 2. 系数读取与插值
# ============================================================


def get_alpha(load_section, moment_section):
    load_section = str(load_section)
    moment_section = str(moment_section)

    if load_section in HALF_ALPHA_TABLE and moment_section in HALF_ALPHA_TABLE[load_section]:
        return HALF_ALPHA_TABLE[load_section][moment_section]

    mirror_load = MIRROR_SECTION[load_section]
    mirror_moment = MIRROR_SECTION[moment_section]

    if mirror_load in HALF_ALPHA_TABLE and mirror_moment in HALF_ALPHA_TABLE[mirror_load]:
        return HALF_ALPHA_TABLE[mirror_load][mirror_moment]

    raise KeyError(f"缺少弯矩系数 alpha：load={load_section}, section={moment_section}")


def get_beta(load_section, shear_section):
    load_section = str(load_section)
    shear_section = str(shear_section)

    if load_section in HALF_BETA_TABLE and shear_section in HALF_BETA_TABLE[load_section]:
        return HALF_BETA_TABLE[load_section][shear_section]

    mirror_load = MIRROR_SECTION[load_section]
    mirror_shear = SHEAR_MIRROR[shear_section]

    if mirror_load in HALF_BETA_TABLE and mirror_shear in HALF_BETA_TABLE[mirror_load]:
        return -HALF_BETA_TABLE[mirror_load][mirror_shear]

    raise KeyError(f"缺少剪力系数 beta：load={load_section}, section={shear_section}")


def interpolate_value(v1, v2, t):
    return (1 - t) * v1 + t * v2


def get_interpolated_alpha(load_id, moment_section):
    item = next(x for x in LOAD_INTERPOLATIONS if x[0] == load_id)
    _, _, left_key, right_key, t = item
    return interpolate_value(get_alpha(left_key, moment_section), get_alpha(right_key, moment_section), t)


def get_interpolated_beta(load_id, shear_section):
    item = next(x for x in LOAD_INTERPOLATIONS if x[0] == load_id)
    _, _, left_key, right_key, t = item
    return interpolate_value(get_beta(left_key, shear_section), get_beta(right_key, shear_section), t)


def build_interpolated_coefficient_tables():
    alpha_rows = []
    beta_rows = []

    for load_id, load_name, left_key, right_key, t in LOAD_INTERPOLATIONS:
        row = {"荷载点": load_id, "位置": load_name, "插值": f"{left_key}~{right_key}, t={t:.3f}"}
        for sec in MOMENT_SECTIONS_FULL:
            row[sec] = round(get_interpolated_alpha(load_id, sec), 5)
        alpha_rows.append(row)

        brow = {"荷载点": load_id, "位置": load_name, "插值": f"{left_key}~{right_key}, t={t:.3f}"}
        for sec in SHEAR_SECTIONS_FULL:
            brow[SHEAR_NAME_CN[sec]] = round(get_interpolated_beta(load_id, sec), 5)
        beta_rows.append(brow)

    return pd.DataFrame(alpha_rows), pd.DataFrame(beta_rows)


# ============================================================
# 3. 参数读取与基础计算
# ============================================================


def pget(data, key, default):
    try:
        value = data.get(key, default)
        return default if value is None else value
    except Exception:
        return default


def get_layout_value(key, default):
    layout_scheme = st.session_state.get("layout_scheme", None)
    if isinstance(layout_scheme, dict) and key in layout_scheme:
        return layout_scheme[key]
    return default


def get_basic_parameters():
    project = get_project_data()
    load = get_load_data()
    material = get_material_data()
    factors = get_factor_data()

    column_grid_m = float(pget(project, "column_grid_m", 6.0))
    slab_span_m = float(get_layout_value("板跨/次梁间距(m)", pget(project, "slab_span_m", 2.0)))
    secondary_span_m = float(get_layout_value("次梁跨度(m)", column_grid_m))
    main_span_m = float(get_layout_value("主梁跨度(m)", column_grid_m))

    return {
        "project": project,
        "load": load,
        "material": material,
        "factors": factors,
        "slab_span_m": slab_span_m,
        "secondary_span_m": secondary_span_m,
        "main_span_m": main_span_m,
    }


def calculate_main_beam_loads():
    data = get_basic_parameters()
    project = data["project"]
    load = data["load"]
    factors = data["factors"]

    rc_gamma = float(pget(load, "rc_unit_weight_kN_m3", 25.0))
    plaster_gamma = float(pget(load, "plaster_unit_weight_kN_m3", 17.0))
    plaster_t = float(pget(load, "plaster_thickness_m", 0.015))
    terrazzo = float(pget(load, "terrazzo_load_kN_m2", 0.65))
    live = float(pget(load, "live_load_kN_m2", 4.0))

    slab_h_m = float(pget(project, "slab_thickness_mm", 90)) / 1000
    secondary_b_m = float(pget(project, "secondary_beam_b_mm", 200)) / 1000
    secondary_h_m = float(pget(project, "secondary_beam_h_mm", 500)) / 1000
    main_b_m = float(pget(project, "main_beam_b_mm", 300)) / 1000
    main_h_m = float(pget(project, "main_beam_h_mm", 600)) / 1000

    slab_span = data["slab_span_m"]
    secondary_span = data["secondary_span_m"]

    gamma0 = float(pget(factors, "gamma0", 1.0))
    gammaG = float(pget(factors, "gammaG_unfavorable", 1.05))
    gammaQ = float(pget(factors, "gammaQ_general", 1.20))

    slab_gk_area = rc_gamma * slab_h_m + terrazzo + plaster_gamma * plaster_t

    secondary_gk_from_slab = slab_gk_area * slab_span
    secondary_gk_self = rc_gamma * secondary_b_m * max(secondary_h_m - slab_h_m, 0)
    secondary_gk_plaster = plaster_gamma * plaster_t * max(secondary_h_m - slab_h_m, 0) * 2
    secondary_gk_line = secondary_gk_from_slab + secondary_gk_self + secondary_gk_plaster

    Gk_from_secondary = secondary_gk_line * secondary_span
    Gk_main_self = rc_gamma * main_b_m * max(main_h_m - slab_h_m, 0) * slab_span
    Gk_main_plaster = plaster_gamma * plaster_t * max(main_h_m - slab_h_m, 0) * 2 * slab_span
    Gk = Gk_from_secondary + Gk_main_self + Gk_main_plaster

    Qk = live * secondary_span * slab_span

    G = gamma0 * gammaG * Gk
    Q = gamma0 * gammaQ * Qk

    table = pd.DataFrame([
        ["板面恒载标准值", f"{rc_gamma:g}×{slab_h_m:.3f}+{terrazzo:g}+{plaster_gamma:g}×{plaster_t:.3f}", slab_gk_area, "kN/m²"],
        ["次梁线恒载标准值", "板传恒载+次梁自重+次梁侧面粉刷", secondary_gk_line, "kN/m"],
        ["由次梁传来恒载", f"{secondary_gk_line:.3f}×{secondary_span:.3f}", Gk_from_secondary, "kN"],
        ["主梁自重", f"{rc_gamma:g}×{main_b_m:.3f}×({main_h_m:.3f}-{slab_h_m:.3f})×{slab_span:.3f}", Gk_main_self, "kN"],
        ["主梁侧面粉刷", f"{plaster_gamma:g}×{plaster_t:.3f}×({main_h_m:.3f}-{slab_h_m:.3f})×2×{slab_span:.3f}", Gk_main_plaster, "kN"],
        ["恒载集中力标准值Gk", "Σ", Gk, "kN"],
        ["恒载集中力设计值G", f"γ0γG Gk={gamma0:g}×{gammaG:g}×Gk", G, "kN"],
        ["活载集中力标准值Qk", f"{live:g}×{secondary_span:.3f}×{slab_span:.3f}", Qk, "kN"],
        ["活载集中力设计值Q", f"γ0γQ Qk={gamma0:g}×{gammaQ:g}×Qk", Q, "kN"],
    ], columns=["项目", "计算式", "数值", "单位"])

    table["数值"] = table["数值"].map(lambda x: round(float(x), 3))

    return {
        "Gk": Gk,
        "Qk": Qk,
        "G": G,
        "Q": Q,
        "secondary_gk_line": secondary_gk_line,
        "table": table,
    }


def calculate_main_beam_spans():
    data = get_basic_parameters()
    project = data["project"]
    main_span = data["main_span_m"]

    bearing_m = float(pget(project, "beam_bearing_length_mm", 240)) / 1000
    column_b_m = float(pget(project, "column_size_mm", 350)) / 1000

    edge_ln = main_span - bearing_m - column_b_m / 2
    edge_lc = edge_ln + bearing_m / 2 + column_b_m / 2
    edge_b_check = max(bearing_m, column_b_m)

    if edge_b_check > 0.05 * edge_lc:
        edge_l0 = 1.05 * edge_ln
        edge_type = "1.05ln"
        edge_rule = "b_check>0.05lc，取l0=1.05ln"
    else:
        edge_l0 = edge_lc
        edge_type = "lc"
        edge_rule = "b_check≤0.05lc，取l0=lc"

    middle_lc = main_span
    middle_ln = main_span - column_b_m
    middle_b_check = column_b_m

    if middle_b_check > 0.05 * middle_lc:
        middle_l0 = 1.05 * middle_ln
        middle_type = "1.05ln"
        middle_rule = "b>0.05lc，取l0=1.05ln"
    else:
        middle_l0 = middle_lc
        middle_type = "lc"
        middle_rule = "b≤0.05lc，取l0=lc"

    spans_l0 = [edge_l0, middle_l0, middle_l0, edge_l0]
    spans_ln = [edge_ln, middle_ln, middle_ln, edge_ln]
    spans_lc = [edge_lc, middle_lc, middle_lc, edge_lc]

    table = pd.DataFrame([
        ["边跨", "墙支座—柱支座", edge_ln, edge_lc, edge_b_check, 0.05 * edge_lc, edge_rule, edge_l0],
        ["中跨", "柱支座—柱支座", middle_ln, middle_lc, middle_b_check, 0.05 * middle_lc, middle_rule, middle_l0],
    ], columns=["位置", "支承情况", "ln净跨(m)", "lc支座中心距(m)", "b_check(m)", "0.05lc(m)", "取值规则", "l0计算跨度(m)"])

    numeric_cols = ["ln净跨(m)", "lc支座中心距(m)", "b_check(m)", "0.05lc(m)", "l0计算跨度(m)"]
    for col in numeric_cols:
        table[col] = table[col].map(lambda x: round(float(x), 3))

    return {
        "edge_ln_m": edge_ln,
        "middle_ln_m": middle_ln,
        "edge_lc_m": edge_lc,
        "middle_lc_m": middle_lc,
        "edge_l0_m": edge_l0,
        "middle_l0_m": middle_l0,
        "edge_l0_type": edge_type,
        "middle_l0_type": middle_type,
        "spans_l0": spans_l0,
        "spans_ln": spans_ln,
        "spans_lc": spans_lc,
        "support_width_m": column_b_m,
        "table": table,
    }


def section_span_index(moment_section):
    s = str(moment_section)
    if s in ["2", "4", "5", "6", "8"]:
        return 0
    if s in ["12", "14", "15", "16", "18"]:
        return 1
    if s in ["22", "24", "25", "26", "28"]:
        return 2
    if s in ["32", "34", "35", "36", "38"]:
        return 3
    return None


def moment_l0_for_section(moment_section, span_result):
    s = str(moment_section)
    spans = span_result["spans_l0"]
    if s == "B":
        return 0.5 * (spans[0] + spans[1])
    if s == "C":
        return 0.5 * (spans[1] + spans[2])
    if s == "D":
        return 0.5 * (spans[2] + spans[3])
    idx = section_span_index(s)
    if idx is None:
        return float(np.mean(spans))
    return spans[idx]


# ============================================================
# 4. 内力计算与包络
# ============================================================


def calculate_constant_effects(load_result, span_result):
    G = load_result["G"]
    rows_m = []
    rows_v = []

    for sec in MOMENT_SECTIONS_FULL:
        l0 = moment_l0_for_section(sec, span_result)
        value = sum(get_interpolated_alpha(load_id, sec) * G * l0 for load_id, *_ in LOAD_INTERPOLATIONS)
        rows_m.append({"截面": sec, "MG(kN·m)": value})

    for sec in SHEAR_SECTIONS_FULL:
        value = sum(get_interpolated_beta(load_id, sec) * G for load_id, *_ in LOAD_INTERPOLATIONS)
        rows_v.append({"截面": SHEAR_NAME_CN[sec], "内部截面": sec, "VG(kN)": value})

    return pd.DataFrame(rows_m), pd.DataFrame(rows_v)


def combo_name(bits):
    active = [LOAD_INTERPOLATIONS[i][0] for i, bit in enumerate(bits) if bit]
    return "+".join(active) if active else "无活载"


def calculate_live_combinations(load_result, span_result):
    G = load_result["G"]
    Q = load_result["Q"]

    moment_rows = []
    shear_rows = []

    for bits in product([0, 1], repeat=len(LOAD_INTERPOLATIONS)):
        cname = combo_name(bits)

        for sec in MOMENT_SECTIONS_FULL:
            l0 = moment_l0_for_section(sec, span_result)
            M = 0.0
            for i, (load_id, *_rest) in enumerate(LOAD_INTERPOLATIONS):
                P = G + (Q if bits[i] else 0.0)
                M += get_interpolated_alpha(load_id, sec) * P * l0
            moment_rows.append({"组合": cname, "截面": sec, "M(kN·m)": M})

        for sec in SHEAR_SECTIONS_FULL:
            V = 0.0
            for i, (load_id, *_rest) in enumerate(LOAD_INTERPOLATIONS):
                P = G + (Q if bits[i] else 0.0)
                V += get_interpolated_beta(load_id, sec) * P
            shear_rows.append({"组合": cname, "截面": SHEAR_NAME_CN[sec], "内部截面": sec, "V(kN)": V})

    return pd.DataFrame(moment_rows), pd.DataFrame(shear_rows)


def calculate_moment_envelope(moment_combo_df):
    rows = []
    for sec in MOMENT_SECTIONS_FULL:
        df = moment_combo_df[moment_combo_df["截面"] == sec]
        max_row = df.loc[df["M(kN·m)"].idxmax()]
        min_row = df.loc[df["M(kN·m)"].idxmin()]
        rows.append({
            "截面": sec,
            "最大弯矩Mmax(kN·m)": round(float(max_row["M(kN·m)"]), 3),
            "Mmax控制组合": max_row["组合"],
            "最小弯矩Mmin(kN·m)": round(float(min_row["M(kN·m)"]), 3),
            "Mmin控制组合": min_row["组合"],
        })
    return pd.DataFrame(rows)


def calculate_shear_envelope(shear_combo_df):
    rows = []
    for sec in SHEAR_SECTIONS_FULL:
        name = SHEAR_NAME_CN[sec]
        df = shear_combo_df[shear_combo_df["内部截面"] == sec]
        max_row = df.loc[df["V(kN)"].idxmax()]
        min_row = df.loc[df["V(kN)"].idxmin()]
        abs_idx = df["V(kN)"].abs().idxmax()
        abs_row = df.loc[abs_idx]
        rows.append({
            "截面": name,
            "内部截面": sec,
            "最大剪力Vmax(kN)": round(float(max_row["V(kN)"]), 3),
            "Vmax控制组合": max_row["组合"],
            "最小剪力Vmin(kN)": round(float(min_row["V(kN)"]), 3),
            "Vmin控制组合": min_row["组合"],
            "控制剪力|V|(kN)": round(abs(float(abs_row["V(kN)"])), 3),
            "|V|控制组合": abs_row["组合"],
        })
    return pd.DataFrame(rows)


def adjacent_span_info(support, side, span_result):
    spans_ln = span_result["spans_ln"]
    types = [span_result["edge_l0_type"], span_result["middle_l0_type"], span_result["middle_l0_type"], span_result["edge_l0_type"]]

    if support == "B":
        idx = 0 if side == "left" else 1
    elif support == "C":
        idx = 1 if side == "left" else 2
    elif support == "D":
        idx = 2 if side == "left" else 3
    else:
        idx = 1

    return spans_ln[idx], types[idx]


def calculate_support_face_moments(moment_combo_df, shear_combo_df, span_result):
    rows = []
    support_width = span_result["support_width_m"]
    supports = {
        "B": ("VB_left", "VB_right"),
        "C": ("VC_left", "VC_right"),
        "D": ("VD_left", "VD_right"),
    }

    for combo in moment_combo_df["组合"].unique():
        for support, (left_shear_key, right_shear_key) in supports.items():
            m_df = moment_combo_df[(moment_combo_df["组合"] == combo) & (moment_combo_df["截面"] == support)]
            if m_df.empty:
                continue
            Mc = float(m_df["M(kN·m)"].iloc[0])

            for side, shear_key, side_cn in [("left", left_shear_key, "左边缘"), ("right", right_shear_key, "右边缘")]:
                v_df = shear_combo_df[(shear_combo_df["组合"] == combo) & (shear_combo_df["内部截面"] == shear_key)]
                if v_df.empty:
                    continue
                V0 = float(v_df["V(kN)"].iloc[0])
                ln_adj, l0_type = adjacent_span_info(support, side, span_result)

                if l0_type == "1.05ln":
                    reduction = 0.025 * ln_adj * abs(V0)
                    rule = "l0=1.05ln，M'=|Mc|-0.025ln|V0|"
                else:
                    reduction = support_width / 2 * abs(V0)
                    rule = "l0=lc，M'=|Mc|-b/2|V0|"

                Mface_abs = max(abs(Mc) - reduction, 0.0)
                Mface = -Mface_abs if Mc < 0 else Mface_abs

                rows.append({
                    "组合": combo,
                    "支座": support,
                    "边缘": side_cn,
                    "位置": f"{support}{side_cn}",
                    "Mc中心线弯矩(kN·m)": round(Mc, 3),
                    "V0(kN)": round(V0, 3),
                    "相邻净跨ln(m)": round(ln_adj, 3),
                    "跨度类型": l0_type,
                    "修正值(kN·m)": round(reduction, 3),
                    "支座边缘弯矩M'(kN·m)": round(Mface, 3),
                    "修正规则": rule,
                })

    return pd.DataFrame(rows)


def calculate_support_face_envelope(face_df):
    rows = []
    for pos in face_df["位置"].unique():
        df = face_df[face_df["位置"] == pos]
        min_row = df.loc[df["支座边缘弯矩M'(kN·m)"].idxmin()]
        max_row = df.loc[df["支座边缘弯矩M'(kN·m)"].idxmax()]
        rows.append({
            "位置": pos,
            "支座": min_row["支座"],
            "边缘": min_row["边缘"],
            "最大弯矩Mmax(kN·m)": round(float(max_row["支座边缘弯矩M'(kN·m)"]), 3),
            "Mmax控制组合": max_row["组合"],
            "最小弯矩Mmin(kN·m)": round(float(min_row["支座边缘弯矩M'(kN·m)"]), 3),
            "Mmin控制组合": min_row["组合"],
            "修正规则": min_row["修正规则"],
        })
    return pd.DataFrame(rows)


# ============================================================
# 5. 截面计算
# ============================================================


def get_h0(main_h_mm, cover_mm, layer_mode):
    if layer_mode == "一层钢筋，a=c+10":
        a = cover_mm + 10
    elif layer_mode == "两层钢筋，a=c+35":
        a = cover_mm + 35
    else:
        a = cover_mm + 10
    return main_h_mm - a, a


def calculate_flange_widths(span_result, h0_mm):
    data = get_basic_parameters()
    project = data["project"]

    b_mm = float(pget(project, "main_beam_b_mm", 300))
    hf_mm = float(pget(project, "slab_thickness_mm", 90))
    main_beam_spacing_mm = data["secondary_span_m"] * 1000
    sn_mm = main_beam_spacing_mm - b_mm
    b_plus_sn = b_mm + sn_mm

    ratio = hf_mm / h0_mm if h0_mm > 0 else 0
    if ratio >= 0.1:
        h_limit = float("inf")
        h_limit_note = "hf'/h0≥0.1，不受翼缘高度限制"
    else:
        h_limit = b_mm + 12 * hf_mm
        h_limit_note = "hf'/h0<0.1，取b+12hf'参与限制"

    bf_edge = min(span_result["edge_l0_m"] * 1000 / 3, b_plus_sn, h_limit)
    bf_middle = min(span_result["middle_l0_m"] * 1000 / 3, b_plus_sn, h_limit)

    table = pd.DataFrame([
        ["边跨", span_result["edge_l0_m"] * 1000 / 3, b_plus_sn, "∞" if math.isinf(h_limit) else h_limit, bf_edge],
        ["中跨", span_result["middle_l0_m"] * 1000 / 3, b_plus_sn, "∞" if math.isinf(h_limit) else h_limit, bf_middle],
    ], columns=["位置", "l0/3(mm)", "b+sn(mm)", "翼缘高度限制(mm)", "bf'采用(mm)"])

    for col in ["l0/3(mm)", "b+sn(mm)", "bf'采用(mm)"]:
        table[col] = table[col].map(lambda x: round(float(x), 1))

    return {
        "bf_edge_mm": bf_edge,
        "bf_middle_mm": bf_middle,
        "hf_mm": hf_mm,
        "sn_mm": sn_mm,
        "ratio": ratio,
        "note": h_limit_note,
        "table": table,
    }


def rectangular_as(M_kNm, b_mm, h0_mm, fc, fy, gamma_d):
    M_Nmm = gamma_d * abs(M_kNm) * 1e6
    denom = fc * b_mm * h0_mm ** 2
    if denom <= 0:
        return None
    alpha_s = M_Nmm / denom
    if alpha_s >= 0.5:
        return {"alpha_s": alpha_s, "xi": None, "As_calc": None, "status": "αs过大，截面不足"}
    xi = 1 - math.sqrt(max(1 - 2 * alpha_s, 0))
    As = xi * fc * b_mm * h0_mm / fy
    return {"alpha_s": alpha_s, "xi": xi, "As_calc": As, "status": "可计算"}


def t_section_as(M_kNm, bf_mm, b_mm, hf_mm, h0_mm, fc, fy, gamma_d):
    M_design = gamma_d * abs(M_kNm) * 1e6
    M_flange_limit = fc * bf_mm * hf_mm * (h0_mm - hf_mm / 2)

    if M_design <= M_flange_limit:
        result = rectangular_as(M_kNm, bf_mm, h0_mm, fc, fy, gamma_d)
        if result is None:
            return None
        result["section_type"] = "第一类T形，按bf'矩形截面"
        result["M_flange_limit_kNm"] = M_flange_limit / gamma_d / 1e6
        return result

    # 第二类T形截面
    flange_force = fc * (bf_mm - b_mm) * hf_mm
    flange_moment = flange_force * (h0_mm - hf_mm / 2)
    web_moment = M_design - flange_moment
    temp = h0_mm ** 2 - 2 * web_moment / (fc * b_mm)
    if temp < 0:
        return {"alpha_s": None, "xi": None, "As_calc": None, "section_type": "第二类T形", "M_flange_limit_kNm": M_flange_limit / gamma_d / 1e6, "status": "截面不足"}
    x = h0_mm - math.sqrt(temp)
    As = (flange_force + fc * b_mm * x) / fy
    alpha_equiv = M_design / (fc * b_mm * h0_mm ** 2)
    return {"alpha_s": alpha_equiv, "xi": x / h0_mm, "As_calc": As, "section_type": "第二类T形", "M_flange_limit_kNm": M_flange_limit / gamma_d / 1e6, "status": "可计算"}


def calculate_flexural_reinforcement(moment_envelope_df, support_face_envelope_df, flange_result, h0_mm, a_mm):
    data = get_basic_parameters()
    project = data["project"]
    material = data["material"]

    fc = float(pget(material, "fc_N_mm2", 9.6))
    fy = float(pget(material, "beam_main_rebar_fy_N_mm2", 300.0))
    gamma_d = float(st.session_state.get("main_beam_gamma_d", 1.2))

    b_mm = float(pget(project, "main_beam_b_mm", 300))
    h_mm = float(pget(project, "main_beam_h_mm", 600))
    hf_mm = flange_result["hf_mm"]
    rho_min = 0.0015
    As_min = rho_min * b_mm * h_mm

    design_items = [
        {"名称": "边跨中1", "类型": "跨中正弯矩", "截面": "5", "bf": flange_result["bf_edge_mm"], "截面形式": "T形"},
        {"名称": "支座B", "类型": "支座负弯矩", "faces": ["B左边缘", "B右边缘"], "截面形式": "矩形"},
        {"名称": "中间跨中2", "类型": "跨中正弯矩", "截面": "15", "bf": flange_result["bf_middle_mm"], "截面形式": "T形"},
        {"名称": "支座C", "类型": "支座负弯矩", "faces": ["C左边缘", "C右边缘"], "截面形式": "矩形"},
        {"名称": "中间跨中3", "类型": "跨中正弯矩", "截面": "25", "bf": flange_result["bf_middle_mm"], "截面形式": "T形"},
        {"名称": "支座D", "类型": "支座负弯矩", "faces": ["D左边缘", "D右边缘"], "截面形式": "矩形"},
        {"名称": "边跨中4", "类型": "跨中正弯矩", "截面": "35", "bf": flange_result["bf_edge_mm"], "截面形式": "T形"},
    ]

    rows = []
    for item in design_items:
        if item["类型"] == "跨中正弯矩":
            row = moment_envelope_df[moment_envelope_df["截面"] == item["截面"]].iloc[0]
            M = float(row["最大弯矩Mmax(kN·m)"])
            control = row["Mmax控制组合"]
            b_or_bf = item["bf"]
            res = t_section_as(M, item["bf"], b_mm, hf_mm, h0_mm, fc, fy, gamma_d)
            section_desc = res.get("section_type", "T形") if res else "T形"
        else:
            df = support_face_envelope_df[support_face_envelope_df["位置"].isin(item["faces"])]
            row = df.loc[df["最小弯矩Mmin(kN·m)"].idxmin()]
            M = float(row["最小弯矩Mmin(kN·m)"])
            control = row["Mmin控制组合"]
            b_or_bf = b_mm
            res = rectangular_as(M, b_mm, h0_mm, fc, fy, gamma_d)
            section_desc = "矩形截面"

        if res is None or res.get("As_calc") is None:
            rows.append({
                "计算截面": item["名称"], "截面形式": section_desc, "M或M'(kN·m)": round(abs(M), 3),
                "b或bf'(mm)": round(b_or_bf, 1), "h0(mm)": round(h0_mm, 1), "a(mm)": round(a_mm, 1),
                "αs": None, "ξ": None, "As计算(mm²)": None, "As,min(mm²)": round(As_min, 1),
                "As采用(mm²)": None, "控制组合": control, "状态": "无法计算或截面不足",
            })
            continue

        As_calc = res["As_calc"]
        As_req = max(As_calc, As_min)
        rows.append({
            "计算截面": item["名称"],
            "截面形式": section_desc,
            "M或M'(kN·m)": round(abs(M), 3),
            "b或bf'(mm)": round(b_or_bf, 1),
            "h0(mm)": round(h0_mm, 1),
            "a(mm)": round(a_mm, 1),
            "αs": round(float(res["alpha_s"]), 4) if res.get("alpha_s") is not None else None,
            "ξ": round(float(res["xi"]), 4) if res.get("xi") is not None else None,
            "As计算(mm²)": round(As_calc, 1),
            "As,min(mm²)": round(As_min, 1),
            "As采用(mm²)": round(As_req, 1),
            "控制组合": control,
            "状态": res.get("status", "可计算"),
        })

    return pd.DataFrame(rows)


def calculate_shear_reinforcement(shear_envelope_df, h0_mm):
    data = get_basic_parameters()
    project = data["project"]
    material = data["material"]

    fc = float(pget(material, "fc_N_mm2", 9.6))
    fyv = float(pget(material, "stirrup_fyv_N_mm2", 270.0))
    gamma_d = float(st.session_state.get("main_beam_gamma_d", 1.2))
    b_mm = float(pget(project, "main_beam_b_mm", 300))
    rho_sv_min = 0.0012
    asv_s_min = rho_sv_min * b_mm

    rows = []
    for _, row in shear_envelope_df.iterrows():
        V = float(row["控制剪力|V|(kN)"])
        gammaV_N = gamma_d * V * 1000
        section_limit_N = 0.25 * fc * b_mm * h0_mm
        Vc_N = 0.07 * fc * b_mm * h0_mm

        if gammaV_N <= Vc_N:
            asv_s_calc = 0.0
            control = "构造配箍控制"
        else:
            asv_s_calc = (gammaV_N - Vc_N) / (1.25 * fyv * h0_mm)
            control = "计算配箍控制" if asv_s_calc > asv_s_min else "最小配箍率控制"

        asv_s_req = max(asv_s_calc, asv_s_min)
        rows.append({
            "截面": row["截面"],
            "V(kN)": round(V, 3),
            "γdV(kN)": round(gammaV_N / 1000, 3),
            "0.25fcbh0(kN)": round(section_limit_N / 1000, 3),
            "Vc=0.07fcbh0(kN)": round(Vc_N / 1000, 3),
            "Asv/s计算(mm²/mm)": round(max(asv_s_calc, 0), 4),
            "Asv/s,min(mm²/mm)": round(asv_s_min, 4),
            "Asv/s采用(mm²/mm)": round(asv_s_req, 4),
            "Asv/s采用(mm²/m)": round(asv_s_req * 1000, 1),
            "控制情况": control,
            "截面尺寸验算": "通过" if gammaV_N <= section_limit_N else "不通过",
        })

    return pd.DataFrame(rows)


# ============================================================
# 6. 图形
# ============================================================


def support_positions(spans):
    xs = [0.0]
    for s in spans:
        xs.append(xs[-1] + s)
    return xs


def x_of_moment_section(sec, spans):
    xs = support_positions(spans)
    mapping = {
        "2": xs[0] + 0.2 * spans[0], "4": xs[0] + 0.4 * spans[0], "5": xs[0] + 0.5 * spans[0], "6": xs[0] + 0.6 * spans[0], "8": xs[0] + 0.8 * spans[0], "B": xs[1],
        "12": xs[1] + 0.2 * spans[1], "14": xs[1] + 0.4 * spans[1], "15": xs[1] + 0.5 * spans[1], "16": xs[1] + 0.6 * spans[1], "18": xs[1] + 0.8 * spans[1], "C": xs[2],
        "22": xs[2] + 0.2 * spans[2], "24": xs[2] + 0.4 * spans[2], "25": xs[2] + 0.5 * spans[2], "26": xs[2] + 0.6 * spans[2], "28": xs[2] + 0.8 * spans[2], "D": xs[3],
        "32": xs[3] + 0.2 * spans[3], "34": xs[3] + 0.4 * spans[3], "35": xs[3] + 0.5 * spans[3], "36": xs[3] + 0.6 * spans[3], "38": xs[3] + 0.8 * spans[3],
    }
    return mapping[sec]


def draw_moment_envelope(moment_envelope_df, span_result):
    spans = span_result["spans_l0"]
    xs_support = support_positions(spans)

    x = []
    y_max = []
    y_min = []
    for sec in MOMENT_SECTIONS_FULL:
        df = moment_envelope_df[moment_envelope_df["截面"] == sec]
        if df.empty:
            continue
        x.append(x_of_moment_section(sec, spans))
        # 图示约定：正弯矩向下，负弯矩向上
        y_max.append(-float(df["最大弯矩Mmax(kN·m)"].iloc[0]))
        y_min.append(-float(df["最小弯矩Mmin(kN·m)"].iloc[0]))

    fig, ax = plt.subplots(figsize=(13, 5.2))
    ax.axhline(0, color="black", linewidth=1.2)
    ax.plot(x, y_max, color="black", linewidth=1.8, marker="o", markersize=3, label="最大正弯矩包络")
    ax.plot(x, y_min, color="black", linewidth=1.8, linestyle="--", marker="s", markersize=3, label="最小负弯矩包络")

    for i, sx in enumerate(xs_support):
        ax.axvline(sx, color="gray", linestyle="--", linewidth=0.7)
        ax.text(sx, 0, chr(ord("A") + i), ha="center", va="bottom", fontsize=10)

    for label, sec in MOMENT_DESIGN_SECTIONS.items():
        df = moment_envelope_df[moment_envelope_df["截面"] == sec]
        if df.empty:
            continue
        sec_x = x_of_moment_section(sec, spans)
        if "支座" in label:
            val = float(df["最小弯矩Mmin(kN·m)"].iloc[0])
            y = -val
            va = "bottom"
        else:
            val = float(df["最大弯矩Mmax(kN·m)"].iloc[0])
            y = -val
            va = "top"
        ax.text(sec_x, y, f"{label}\n{abs(val):.1f}", ha="center", va=va, fontsize=8)

    ax.set_title("主梁弯矩包络图")
    ax.set_xlabel("主梁计算位置，按弯矩计算跨度l0布置")
    ax.set_ylabel("M图示方向：正弯矩向下，负弯矩向上 / kN·m")
    ax.grid(True, linestyle="--", alpha=0.3)
    ax.legend()
    return fig


def draw_shear_envelope(shear_envelope_df, span_result):
    spans = span_result["spans_ln"]
    xs = support_positions(spans)
    position_map = {
        "VA": xs[0],
        "VB_left": xs[1] - 0.03,
        "VB_right": xs[1] + 0.03,
        "VC_left": xs[2] - 0.03,
        "VC_right": xs[2] + 0.03,
        "VD_left": xs[3] - 0.03,
        "VD_right": xs[3] + 0.03,
        "VE": xs[4],
    }

    fig, ax = plt.subplots(figsize=(13, 4.8))
    ax.axhline(0, color="black", linewidth=1.2)

    for sec in SHEAR_SECTIONS_FULL:
        df = shear_envelope_df[shear_envelope_df["内部截面"] == sec]
        if df.empty:
            continue
        x = position_map[sec]
        vmax = float(df["最大剪力Vmax(kN)"].iloc[0])
        vmin = float(df["最小剪力Vmin(kN)"].iloc[0])
        ax.plot(x, vmax, marker="o", color="black")
        ax.plot(x, vmin, marker="s", color="black")
        ax.plot([x, x], [vmin, vmax], color="black", linewidth=1.0)
        ax.text(x, vmax, f"{SHEAR_NAME_CN[sec]}\n{vmax:.1f}", ha="center", va="bottom", fontsize=8)
        ax.text(x, vmin, f"{vmin:.1f}", ha="center", va="top", fontsize=8)

    for i, sx in enumerate(xs):
        ax.axvline(sx, color="gray", linestyle="--", linewidth=0.7)
        ax.text(sx, 0, chr(ord("A") + i), ha="center", va="bottom", fontsize=10)

    ax.set_title("主梁支座剪力包络图")
    ax.set_xlabel("主梁计算位置，按净跨ln布置")
    ax.set_ylabel("V / kN")
    ax.grid(True, linestyle="--", alpha=0.3)
    return fig


# ============================================================
# 7. 计算书说明
# ============================================================


def build_calculation_note(load_result, span_result, flange_result, h0_mm, a_mm):
    return f"""
主梁按四跨等跨连续梁计算。主梁承受由次梁传来的集中荷载，每跨两处集中荷载，实际位于跨内三分点。由于所给移动集中荷载系数表未列出1/3和2/3位置，程序按相邻表列截面进行线性插值：1/3位置由0.2l0与0.4l0两行插值得到，2/3位置由0.6l0与0.8l0两行插值得到。

主梁集中恒载标准值Gk={load_result['Gk']:.3f}kN，集中活载标准值Qk={load_result['Qk']:.3f}kN；设计值G={load_result['G']:.3f}kN，Q={load_result['Q']:.3f}kN。恒载在所有集中力位置满布，活载对8个集中力位置枚举有/无共256种组合，逐项叠加并取弯矩、剪力包络。

主梁弯矩计算采用M=Σα_iP_i l0，剪力计算采用V=Σβ_iP_i。跨度按弹性方法确定：梁一般取l0=lc；当支座宽度b>0.05lc时，取l0=1.05ln。本题边跨l01={span_result['edge_l0_m']:.3f}m，中跨l02={span_result['middle_l0_m']:.3f}m。剪力图采用净跨ln作为横向长度。

支座负弯矩由支座中心线弯矩修正至支座边缘。若l0=lc，M'=|Mc|-b/2|V0|；若l0=1.05ln，M'=|Mc|-0.025ln|V0|。正截面计算时，跨中正弯矩截面按T形截面，支座负弯矩截面按矩形截面。主梁有效高度取h0=h-a，本次a={a_mm:.1f}mm，h0={h0_mm:.1f}mm。T形截面翼缘宽度按l0/3、b+sn及翼缘高度条件取较小值；{flange_result['note']}。

斜截面计算暂不考虑弯起钢筋抗剪，即取Vsb=0，仅由混凝土与箍筋承担剪力。输出As和Asv/s，不自动选择具体钢筋直径、根数或箍筋间距。
"""


# ============================================================
# 8. Streamlit 页面
# ============================================================


def render_main_beam_page():
    st.markdown("## 主梁计算")

    st.info("本模块采用：四跨连续主梁、每跨两个三分点集中荷载、移动集中荷载系数表插值、活载组合枚举。当前只输出As与Asv/s，不自动选筋。")

    data = get_basic_parameters()
    project = data["project"]

    with st.expander("计算设置", expanded=True):
        col1, col2, col3 = st.columns(3)
        with col1:
            gamma_d = st.number_input("钢筋混凝土结构系数 γd", value=float(st.session_state.get("main_beam_gamma_d", 1.2)), step=0.05, format="%.2f")
            st.session_state["main_beam_gamma_d"] = gamma_d
        with col2:
            layer_mode = st.selectbox("主梁纵筋层数估算", ["一层钢筋，a=c+10", "两层钢筋，a=c+35"], index=0)
        with col3:
            show_all_combos = st.checkbox("显示全部256个活载组合内力表", value=False)

    main_h_mm = float(pget(project, "main_beam_h_mm", 600))
    cover_mm = float(pget(project, "beam_cover_mm", 30))
    h0_mm, a_mm = get_h0(main_h_mm, cover_mm, layer_mode)

    load_result = calculate_main_beam_loads()
    span_result = calculate_main_beam_spans()
    alpha_interp_df, beta_interp_df = build_interpolated_coefficient_tables()
    moment_combo_df, shear_combo_df = calculate_live_combinations(load_result, span_result)
    moment_envelope_df = calculate_moment_envelope(moment_combo_df)
    shear_envelope_df = calculate_shear_envelope(shear_combo_df)
    support_face_df = calculate_support_face_moments(moment_combo_df, shear_combo_df, span_result)
    support_face_envelope_df = calculate_support_face_envelope(support_face_df)
    flange_result = calculate_flange_widths(span_result, h0_mm)
    flexural_df = calculate_flexural_reinforcement(moment_envelope_df, support_face_envelope_df, flange_result, h0_mm, a_mm)
    shear_rebar_df = calculate_shear_reinforcement(shear_envelope_df, h0_mm)

    st.markdown("### 1. 荷载计算")
    st.dataframe(load_result["table"], use_container_width=True, hide_index=True)

    st.markdown("### 2. 计算跨度")
    st.dataframe(span_result["table"], use_container_width=True, hide_index=True)

    st.markdown("### 3. 三分点集中荷载插值系数")
    with st.expander("弯矩系数 α，已由表列截面插值到1/3和2/3位置"):
        st.dataframe(alpha_interp_df, use_container_width=True, hide_index=True)
    with st.expander("剪力系数 β，已由表列截面插值到1/3和2/3位置"):
        st.dataframe(beta_interp_df, use_container_width=True, hide_index=True)

    st.markdown("### 4. 内力包络")
    st.markdown("#### 弯矩包络表")
    st.dataframe(moment_envelope_df, use_container_width=True, hide_index=True)
    st.markdown("#### 剪力包络表")
    st.dataframe(shear_envelope_df, use_container_width=True, hide_index=True)

    if show_all_combos:
        with st.expander("全部弯矩组合表"):
            st.dataframe(moment_combo_df.round(3), use_container_width=True, hide_index=True)
        with st.expander("全部剪力组合表"):
            st.dataframe(shear_combo_df.round(3), use_container_width=True, hide_index=True)

    st.markdown("### 5. 支座边缘弯矩修正")
    st.dataframe(support_face_envelope_df, use_container_width=True, hide_index=True)
    with st.expander("支座边缘弯矩全部组合计算表"):
        st.dataframe(support_face_df, use_container_width=True, hide_index=True)

    st.markdown("### 6. 弯矩及剪力包络图")
    st.pyplot(draw_moment_envelope(moment_envelope_df, span_result))
    st.pyplot(draw_shear_envelope(shear_envelope_df, span_result))

    st.markdown("### 7. T形截面翼缘宽度")
    st.dataframe(flange_result["table"], use_container_width=True, hide_index=True)
    st.caption(f"hf'/h0 = {flange_result['ratio']:.3f}。{flange_result['note']}")

    st.markdown("### 8. 正截面As计算")
    st.dataframe(flexural_df, use_container_width=True, hide_index=True)

    st.markdown("### 9. 斜截面Asv/s计算")
    st.dataframe(shear_rebar_df, use_container_width=True, hide_index=True)
    st.caption("斜截面计算暂不考虑弯起钢筋抗剪，取Vsb=0。")

    st.markdown("### 10. 计算书说明")
    st.text_area("可复制说明", build_calculation_note(load_result, span_result, flange_result, h0_mm, a_mm), height=320)


if __name__ == "__main__":
    render_main_beam_page()
