# secondary_beam_module.py
# 次梁计算模块
# 功能：
# 1. 次梁荷载计算
# 2. 弹性方法计算跨度
# 3. 次梁折算荷载
# 4. 五跨连续梁弯矩、剪力计算
# 5. 支座边缘弯矩修正
# 6. 弯矩包络图、剪力包络图
# 7. T形截面翼缘计算宽度
# 8. 正截面 As 计算
# 9. 斜截面 Asv/s 计算
# 说明：本模块只输出面积计算结果，不自动给出具体钢筋直径、根数、间距。

import math
import pandas as pd
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
from matplotlib import font_manager

from state_manager import (
    get_project_data,
    get_load_data,
    get_material_data,
    get_factor_data,
)


# ============================================================
# 0. Matplotlib 中文字体设置
# ============================================================

plt.rcParams["axes.unicode_minus"] = False


def setup_matplotlib_chinese_font():
    candidate_fonts = [
        "Microsoft YaHei",
        "SimHei",
        "Noto Sans CJK SC",
        "PingFang SC",
        "WenQuanYi Micro Hei",
        "Arial Unicode MS",
    ]
    installed_fonts = {font.name for font in font_manager.fontManager.ttflist}
    for font_name in candidate_fonts:
        if font_name in installed_fonts:
            plt.rcParams["font.sans-serif"] = [font_name]
            plt.rcParams["axes.unicode_minus"] = False
            return font_name
    return None


CURRENT_CHINESE_FONT = setup_matplotlib_chinese_font()


# ============================================================
# 1. 五跨连续梁内力系数
# ============================================================
# 本模块沿用五跨连续梁均布荷载内力系数表。
# 恒荷载满布；活荷载按最不利布置。
# M = α g' l0² + α1 q' l0²
# V = β g' ln + β1 q' ln

MOMENT_LOCATIONS = ["M1", "M2", "M3", "M4", "M5", "MB", "MC", "MD", "ME"]

SHEAR_LOCATIONS = [
    "VA",
    "VB_left",
    "VB_right",
    "VC_left",
    "VC_right",
    "VD_left",
    "VD_right",
    "VE_left",
    "VE_right",
    "VF",
]

FULL_LOAD_COEFFICIENTS = {
    "name": "恒荷载满布",
    "moment": {
        "M1": 0.0781,
        "M2": 0.0331,
        "M3": 0.0462,
        "M4": 0.0331,
        "M5": 0.0781,
        "MB": -0.105,
        "MC": -0.079,
        "MD": -0.079,
        "ME": -0.105,
    },
    "shear": {
        "VA": 0.394,
        "VB_left": -0.606,
        "VB_right": 0.526,
        "VC_left": -0.474,
        "VC_right": 0.500,
        "VD_left": -0.500,
        "VD_right": 0.474,
        "VE_left": -0.526,
        "VE_right": 0.606,
        "VF": -0.394,
    },
}

LIVE_LOAD_CASES = [
    {
        "case": "工况1",
        "description": "活荷载满布",
        "moment": {
            "M1": 0.0781,
            "M2": 0.0331,
            "M3": 0.0462,
            "M4": 0.0331,
            "M5": 0.0781,
            "MB": -0.105,
            "MC": -0.079,
            "MD": -0.079,
            "ME": -0.105,
        },
        "shear": {
            "VA": 0.394,
            "VB_left": -0.606,
            "VB_right": 0.526,
            "VC_left": -0.474,
            "VC_right": 0.500,
            "VD_left": -0.500,
            "VD_right": 0.474,
            "VE_left": -0.526,
            "VE_right": 0.606,
            "VF": -0.394,
        },
    },
    {
        "case": "工况2",
        "description": "活荷载布置于第1、3、5跨",
        "moment": {
            "M1": 0.100,
            "M2": -0.0461,
            "M3": 0.0855,
            "M4": -0.0461,
            "M5": 0.100,
            "MB": -0.053,
            "MC": -0.040,
            "MD": -0.040,
            "ME": -0.053,
        },
        "shear": {
            "VA": 0.447,
            "VB_left": -0.553,
            "VB_right": 0.013,
            "VC_left": 0.013,
            "VC_right": 0.500,
            "VD_left": -0.500,
            "VD_right": -0.013,
            "VE_left": -0.013,
            "VE_right": 0.553,
            "VF": -0.447,
        },
    },
    {
        "case": "工况3",
        "description": "活荷载布置于第2、4跨",
        "moment": {
            "M1": -0.0263,
            "M2": 0.0787,
            "M3": -0.0395,
            "M4": 0.0787,
            "M5": -0.0263,
            "MB": -0.053,
            "MC": -0.040,
            "MD": -0.040,
            "ME": -0.053,
        },
        "shear": {
            "VA": -0.053,
            "VB_left": -0.053,
            "VB_right": 0.513,
            "VC_left": -0.487,
            "VC_right": 0.000,
            "VD_left": 0.000,
            "VD_right": 0.487,
            "VE_left": -0.513,
            "VE_right": 0.053,
            "VF": 0.053,
        },
    },
    {
        "case": "工况4",
        "description": "活荷载按表中第4种不利布置",
        "moment": {
            "M1": 0.073,
            "M2": 0.059,
            "M3": 0.000,
            "M4": 0.078,
            "M5": 0.073,
            "MB": -0.119,
            "MC": -0.022,
            "MD": -0.044,
            "ME": -0.051,
        },
        "shear": {
            "VA": 0.380,
            "VB_left": -0.620,
            "VB_right": 0.598,
            "VC_left": -0.402,
            "VC_right": -0.023,
            "VD_left": -0.023,
            "VD_right": 0.493,
            "VE_left": -0.507,
            "VE_right": 0.052,
            "VF": 0.052,
        },
    },
    {
        "case": "工况5",
        "description": "活荷载按表中第5种不利布置",
        "moment": {
            "M1": 0.000,
            "M2": 0.055,
            "M3": 0.064,
            "M4": 0.055,
            "M5": 0.098,
            "MB": -0.035,
            "MC": -0.110,
            "MD": -0.020,
            "ME": -0.057,
        },
        "shear": {
            "VA": -0.035,
            "VB_left": -0.035,
            "VB_right": 0.424,
            "VC_left": -0.576,
            "VC_right": 0.591,
            "VD_left": -0.409,
            "VD_right": -0.037,
            "VE_left": -0.037,
            "VE_right": 0.557,
            "VF": -0.443,
        },
    },
]

MOMENT_LOCATION_INFO = {
    "M1": {"display": "1", "position": "第一跨跨中", "span_key": "edge"},
    "M2": {"display": "2", "position": "第二跨跨中", "span_key": "middle"},
    "M3": {"display": "3", "position": "第三跨跨中", "span_key": "middle"},
    "M4": {"display": "4", "position": "第四跨跨中", "span_key": "middle"},
    "M5": {"display": "5", "position": "第五跨跨中", "span_key": "edge"},
    "MB": {"display": "B", "position": "第一内支座", "span_key": "support_B_E"},
    "MC": {"display": "C", "position": "第二内支座", "span_key": "middle"},
    "MD": {"display": "D", "position": "第三内支座", "span_key": "middle"},
    "ME": {"display": "E", "position": "第四内支座", "span_key": "support_B_E"},
}

SHEAR_LOCATION_INFO = {
    "VA": {"display": "A", "position": "A支座"},
    "VB_left": {"display": "B左", "position": "B支座左侧"},
    "VB_right": {"display": "B右", "position": "B支座右侧"},
    "VC_left": {"display": "C左", "position": "C支座左侧"},
    "VC_right": {"display": "C右", "position": "C支座右侧"},
    "VD_left": {"display": "D左", "position": "D支座左侧"},
    "VD_right": {"display": "D右", "position": "D支座右侧"},
    "VE_left": {"display": "E左", "position": "E支座左侧"},
    "VE_right": {"display": "E右", "position": "E支座右侧"},
    "VF": {"display": "F", "position": "F支座"},
}


# ============================================================
# 2. 基础取值工具
# ============================================================


def pick_value(data, keys, default):
    """从多个可能的键名中读取参数，避免不同版本文件命名不一致。"""
    for key in keys:
        if key in data and data[key] is not None:
            return data[key]
    return default


def get_layout_value(keys, default):
    layout_scheme = st.session_state.get("layout_scheme", None)
    if isinstance(layout_scheme, dict):
        for key in keys:
            if key in layout_scheme and layout_scheme[key] is not None:
                return layout_scheme[key]
    return default


def get_secondary_basic_params():
    project = get_project_data()
    material = get_material_data()
    factors = get_factor_data()

    b_mm = pick_value(project, ["secondary_beam_b_mm", "secondary_beam_width_mm"], 200)
    h_mm = pick_value(project, ["secondary_beam_h_mm", "secondary_beam_height_mm"], 500)
    slab_h_mm = pick_value(project, ["slab_thickness_mm"], 90)
    main_beam_b_mm = pick_value(project, ["main_beam_b_mm", "main_beam_width_mm"], 300)
    bearing_mm = pick_value(project, ["beam_bearing_length_mm", "secondary_beam_bearing_length_mm"], 240)
    cover_mm = pick_value(project, ["beam_cover_mm", "secondary_beam_cover_mm"], 30)

    span_m_default = pick_value(project, ["secondary_beam_span_m", "secondary_span_m"], 6.0)
    span_m = get_layout_value(["次梁跨(m)", "次梁跨度(m)", "次梁跨"], span_m_default)

    tributary_default = pick_value(project, ["slab_span_m", "secondary_beam_spacing_m"], 2.0)
    tributary_width_m = get_layout_value(["板跨/次梁间距(m)", "板跨(m)", "次梁间距(m)"], tributary_default)

    fc = pick_value(material, ["fc_N_mm2"], 9.6)
    ft = pick_value(material, ["ft_N_mm2"], 1.10)
    fy = pick_value(material, ["beam_rebar_fy_N_mm2", "secondary_beam_rebar_fy_N_mm2"], 300)
    fyv = pick_value(material, ["stirrup_fyv_N_mm2", "fyv_N_mm2", "stirrup_fy_N_mm2"], 270)

    gamma0 = pick_value(factors, ["gamma0"], 1.0)
    gammaG = pick_value(factors, ["gammaG_unfavorable"], 1.05)
    gammaQ = pick_value(factors, ["gammaQ_general"], 1.20)
    gamma_d = pick_value(factors, ["gamma_d", "gammaD", "gamma_structural"], 1.2)

    return {
        "b_mm": float(b_mm),
        "h_mm": float(h_mm),
        "slab_h_mm": float(slab_h_mm),
        "main_beam_b_mm": float(main_beam_b_mm),
        "bearing_mm": float(bearing_mm),
        "cover_mm": float(cover_mm),
        "span_m": float(span_m),
        "tributary_width_m": float(tributary_width_m),
        "fc": float(fc),
        "ft": float(ft),
        "fy": float(fy),
        "fyv": float(fyv),
        "gamma0": float(gamma0),
        "gammaG": float(gammaG),
        "gammaQ": float(gammaQ),
        "gamma_d": float(gamma_d),
    }


def get_effective_depth(h_mm, cover_mm, steel_layer_mode, custom_a_mm):
    if steel_layer_mode == "一层钢筋：a=c+10":
        a_mm = cover_mm + 10
    elif steel_layer_mode == "两层钢筋：a=c+35":
        a_mm = cover_mm + 35
    else:
        a_mm = custom_a_mm
    h0 = h_mm - a_mm
    return a_mm, h0


# ============================================================
# 3. 荷载计算
# ============================================================


def calculate_secondary_beam_load(include_side_plaster=True):
    params = get_secondary_basic_params()
    load = get_load_data()

    b_m = params["b_mm"] / 1000
    h_m = params["h_mm"] / 1000
    slab_h_m = params["slab_h_mm"] / 1000
    tributary_width = params["tributary_width_m"]

    rc_unit = pick_value(load, ["rc_unit_weight_kN_m3"], 25)
    terrazzo = pick_value(load, ["terrazzo_load_kN_m2"], 0.65)
    plaster_unit = pick_value(load, ["plaster_unit_weight_kN_m3"], 17)
    plaster_thickness = pick_value(load, ["plaster_thickness_m"], 0.015)
    live_area = pick_value(load, ["live_load_kN_m2"], 4.0)

    slab_self = rc_unit * slab_h_m
    slab_plaster = plaster_unit * plaster_thickness
    slab_gk_area = slab_self + terrazzo + slab_plaster
    slab_transfer_gk = slab_gk_area * tributary_width

    rib_height = max(h_m - slab_h_m, 0)
    beam_self_gk = rc_unit * b_m * rib_height

    if include_side_plaster:
        side_plaster_gk = plaster_unit * plaster_thickness * rib_height * 2
    else:
        side_plaster_gk = 0.0

    gk = slab_transfer_gk + beam_self_gk + side_plaster_gk
    qk = live_area * tributary_width

    g = params["gamma0"] * params["gammaG"] * gk
    q = params["gamma0"] * params["gammaQ"] * qk

    # 次梁折算荷载
    g_equiv = g + 0.25 * q
    q_equiv = 0.75 * q

    table = pd.DataFrame(
        [
            ["板面恒载标准值", "25h板 + 面层 + 板底抹灰", slab_gk_area, "kN/m²"],
            ["由板传来恒载", "gk,板 × 次梁传荷宽度", slab_transfer_gk, "kN/m"],
            ["次梁自重", "25 × b × (h梁-h板)", beam_self_gk, "kN/m"],
            ["次梁侧面粉刷", "17 × 0.015 × (h梁-h板) × 2", side_plaster_gk, "kN/m"],
            ["恒载标准值 gk", "以上各项求和", gk, "kN/m"],
            ["恒载设计值 g", "γ0γGgk", g, "kN/m"],
            ["活载标准值 qk", "楼面活载 × 次梁传荷宽度", qk, "kN/m"],
            ["活载设计值 q", "γ0γQqk", q, "kN/m"],
            ["折算恒载 g'", "g + 1/4 q", g_equiv, "kN/m"],
            ["折算活载 q'", "3/4 q", q_equiv, "kN/m"],
        ],
        columns=["项目", "计算式", "结果", "单位"],
    )
    table["结果"] = table["结果"].round(3)

    return {
        "slab_gk_area": slab_gk_area,
        "slab_transfer_gk": slab_transfer_gk,
        "beam_self_gk": beam_self_gk,
        "side_plaster_gk": side_plaster_gk,
        "gk": gk,
        "qk": qk,
        "g": g,
        "q": q,
        "g_equiv": g_equiv,
        "q_equiv": q_equiv,
        "table": table,
    }


# ============================================================
# 4. 弹性方法计算跨度
# ============================================================


def calculate_secondary_beam_spans():
    """
    次梁按梁的弹性方法计算跨度：
    一般取 l0 = lc；
    当 b > 0.05lc 时，l0 = 1.05ln。
    剪力计算采用净跨 ln。
    """
    params = get_secondary_basic_params()

    center_span_m = params["span_m"]
    bearing_m = params["bearing_mm"] / 1000
    main_beam_b_m = params["main_beam_b_mm"] / 1000

    # 边跨：墙支座—主梁支座
    edge_ln = center_span_m - bearing_m - main_beam_b_m / 2
    edge_lc = edge_ln + bearing_m / 2 + main_beam_b_m / 2
    edge_b_check = max(bearing_m, main_beam_b_m)

    if edge_b_check > 0.05 * edge_lc:
        edge_l0 = 1.05 * edge_ln
        edge_type = "1.05ln"
        edge_rule = "b_check > 0.05lc，取 l0=1.05ln"
    else:
        edge_l0 = edge_lc
        edge_type = "lc"
        edge_rule = "b_check ≤ 0.05lc，取 l0=lc"

    # 中跨：主梁支座—主梁支座
    middle_lc = center_span_m
    middle_ln = middle_lc - main_beam_b_m
    if main_beam_b_m > 0.05 * middle_lc:
        middle_l0 = 1.05 * middle_ln
        middle_type = "1.05ln"
        middle_rule = "b > 0.05lc，取 l0=1.05ln"
    else:
        middle_l0 = middle_lc
        middle_type = "lc"
        middle_rule = "b ≤ 0.05lc，取 l0=lc"

    spans_l0 = [edge_l0, middle_l0, middle_l0, middle_l0, edge_l0]
    spans_ln = [edge_ln, middle_ln, middle_ln, middle_ln, edge_ln]
    spans_lc = [edge_lc, middle_lc, middle_lc, middle_lc, edge_lc]

    table = pd.DataFrame(
        [
            ["边跨", "墙支座—主梁支座", edge_ln, edge_lc, edge_b_check, 0.05 * edge_lc, edge_rule, edge_l0],
            ["中跨", "主梁支座—主梁支座", middle_ln, middle_lc, main_beam_b_m, 0.05 * middle_lc, middle_rule, middle_l0],
        ],
        columns=["位置", "支承情况", "ln净跨(m)", "lc支座中心距(m)", "b_check(m)", "0.05lc(m)", "取值规则", "l0(m)"],
    )

    for col in ["ln净跨(m)", "lc支座中心距(m)", "b_check(m)", "0.05lc(m)", "l0(m)"]:
        table[col] = table[col].round(3)

    return {
        "edge_ln_m": edge_ln,
        "middle_ln_m": middle_ln,
        "edge_lc_m": edge_lc,
        "middle_lc_m": middle_lc,
        "edge_l0_m": edge_l0,
        "middle_l0_m": middle_l0,
        "edge_l0_type": edge_type,
        "middle_l0_type": middle_type,
        "support_width_m": main_beam_b_m,
        "spans_l0": spans_l0,
        "spans_ln": spans_ln,
        "spans_lc": spans_lc,
        "table": table,
    }


def get_moment_span(location, span_result):
    span_key = MOMENT_LOCATION_INFO[location]["span_key"]
    if span_key in ["edge", "support_B_E"]:
        return span_result["edge_l0_m"]
    return span_result["middle_l0_m"]


def get_shear_span(location, span_result):
    if location in ["VA", "VB_left", "VE_right", "VF"]:
        return span_result["edge_ln_m"]
    return span_result["middle_ln_m"]


# ============================================================
# 5. 内力计算与包络
# ============================================================


def calculate_moment_case_table(load_result, span_result):
    g = load_result["g_equiv"]
    q = load_result["q_equiv"]
    rows = []

    for case in LIVE_LOAD_CASES:
        for loc in MOMENT_LOCATIONS:
            l0 = get_moment_span(loc, span_result)
            alpha_g = FULL_LOAD_COEFFICIENTS["moment"][loc]
            alpha_q = case["moment"][loc]
            Mg = alpha_g * g * l0**2
            Mq = alpha_q * q * l0**2
            M = Mg + Mq
            info = MOMENT_LOCATION_INFO[loc]
            rows.append(
                {
                    "工况": case["case"],
                    "活荷载布置": case["description"],
                    "位置": info["display"],
                    "计算位置": info["position"],
                    "l0(m)": round(l0, 3),
                    "g'l0²": round(g * l0**2, 3),
                    "q'l0²": round(q * l0**2, 3),
                    "α": alpha_g,
                    "α1": alpha_q,
                    "M(kN·m)": round(M, 3),
                }
            )

    return pd.DataFrame(rows)


def calculate_moment_envelope(moment_case_df):
    rows = []
    for loc in MOMENT_LOCATIONS:
        display = MOMENT_LOCATION_INFO[loc]["display"]
        info = MOMENT_LOCATION_INFO[loc]
        df = moment_case_df[moment_case_df["位置"] == display]
        max_row = df.loc[df["M(kN·m)"].idxmax()]
        min_row = df.loc[df["M(kN·m)"].idxmin()]

        if "跨中" in info["position"]:
            control_m = max_row["M(kN·m)"]
            control_case = max_row["工况"]
            rule = "跨中取最大正弯矩"
        else:
            control_m = min_row["M(kN·m)"]
            control_case = min_row["工况"]
            rule = "支座取最小负弯矩"

        rows.append(
            {
                "位置": display,
                "计算位置": info["position"],
                "最大弯矩Mmax(kN·m)": round(max_row["M(kN·m)"], 3),
                "Mmax控制工况": max_row["工况"],
                "最小弯矩Mmin(kN·m)": round(min_row["M(kN·m)"], 3),
                "Mmin控制工况": min_row["工况"],
                "控制弯矩(kN·m)": round(control_m, 3),
                "取值说明": rule,
                "控制工况": control_case,
            }
        )
    return pd.DataFrame(rows)


def calculate_shear_case_table(load_result, span_result):
    g = load_result["g_equiv"]
    q = load_result["q_equiv"]
    rows = []

    for case in LIVE_LOAD_CASES:
        for loc in SHEAR_LOCATIONS:
            ln = get_shear_span(loc, span_result)
            beta_g = FULL_LOAD_COEFFICIENTS["shear"][loc]
            beta_q = case["shear"][loc]
            Vg = beta_g * g * ln
            Vq = beta_q * q * ln
            V = Vg + Vq
            info = SHEAR_LOCATION_INFO[loc]
            rows.append(
                {
                    "工况": case["case"],
                    "活荷载布置": case["description"],
                    "位置": info["display"],
                    "计算位置": info["position"],
                    "ln(m)": round(ln, 3),
                    "g'ln": round(g * ln, 3),
                    "q'ln": round(q * ln, 3),
                    "β": beta_g,
                    "β1": beta_q,
                    "V(kN)": round(V, 3),
                }
            )

    return pd.DataFrame(rows)


def calculate_shear_envelope(shear_case_df):
    rows = []
    for loc in SHEAR_LOCATIONS:
        display = SHEAR_LOCATION_INFO[loc]["display"]
        info = SHEAR_LOCATION_INFO[loc]
        df = shear_case_df[shear_case_df["位置"] == display]
        max_row = df.loc[df["V(kN)"].idxmax()]
        min_row = df.loc[df["V(kN)"].idxmin()]

        if abs(max_row["V(kN)"]) >= abs(min_row["V(kN)"]):
            control_v = max_row["V(kN)"]
            control_case = max_row["工况"]
        else:
            control_v = min_row["V(kN)"]
            control_case = min_row["工况"]

        rows.append(
            {
                "位置": display,
                "计算位置": info["position"],
                "最大剪力Vmax(kN)": round(max_row["V(kN)"], 3),
                "Vmax控制工况": max_row["工况"],
                "最小剪力Vmin(kN)": round(min_row["V(kN)"], 3),
                "Vmin控制工况": min_row["工况"],
                "绝对值控制剪力(kN)": round(control_v, 3),
                "控制工况": control_case,
            }
        )
    return pd.DataFrame(rows)


# ============================================================
# 6. 支座边缘弯矩修正
# ============================================================


def get_adjacent_span_info_for_support_face(support_name, side, span_result):
    if support_name == "B":
        if side == "left":
            return span_result["edge_ln_m"], span_result["edge_l0_type"]
        return span_result["middle_ln_m"], span_result["middle_l0_type"]

    if support_name in ["C", "D"]:
        return span_result["middle_ln_m"], span_result["middle_l0_type"]

    if support_name == "E":
        if side == "left":
            return span_result["middle_ln_m"], span_result["middle_l0_type"]
        return span_result["edge_ln_m"], span_result["edge_l0_type"]

    return span_result["middle_ln_m"], span_result["middle_l0_type"]


def calculate_support_face_moment_case_table(moment_case_df, shear_case_df, span_result):
    """
    次梁支座边缘弯矩：
    当 l0 = lc 时，M' = |Mc| - b/2 |V0|；
    当 l0 = 1.05ln 时，M' = |Mc| - 0.025ln |V0|。
    Mc 与 V0 必须取同一工况。
    """
    support_map = {
        "B": {"moment_position": "B", "left_shear": "B左", "right_shear": "B右"},
        "C": {"moment_position": "C", "left_shear": "C左", "right_shear": "C右"},
        "D": {"moment_position": "D", "left_shear": "D左", "right_shear": "D右"},
        "E": {"moment_position": "E", "left_shear": "E左", "right_shear": "E右"},
    }
    b_support = span_result["support_width_m"]
    rows = []

    for support, info in support_map.items():
        for case_name in moment_case_df["工况"].unique():
            m_row = moment_case_df[
                (moment_case_df["工况"] == case_name)
                & (moment_case_df["位置"] == info["moment_position"])
            ]
            if m_row.empty:
                continue

            Mc = float(m_row["M(kN·m)"].iloc[0])

            for side, shear_pos, label in [
                ("left", info["left_shear"], "左边缘"),
                ("right", info["right_shear"], "右边缘"),
            ]:
                v_row = shear_case_df[
                    (shear_case_df["工况"] == case_name)
                    & (shear_case_df["位置"] == shear_pos)
                ]
                if v_row.empty:
                    continue

                V0 = float(v_row["V(kN)"].iloc[0])
                ln_adjacent, l0_type = get_adjacent_span_info_for_support_face(support, side, span_result)

                if l0_type == "1.05ln":
                    reduction = 0.025 * ln_adjacent * abs(V0)
                    rule = "l0=1.05ln，M'=|Mc|-0.025ln|V0|"
                else:
                    reduction = b_support / 2 * abs(V0)
                    rule = "l0=lc，M'=|Mc|-b/2|V0|"

                M_abs = max(abs(Mc) - reduction, 0)
                M_face = -M_abs if Mc < 0 else M_abs

                rows.append(
                    {
                        "工况": case_name,
                        "支座": support,
                        "边缘": label,
                        "位置": f"{support}{label}",
                        "Mc中心线弯矩(kN·m)": round(Mc, 3),
                        "V0(kN)": round(V0, 3),
                        "ln相邻净跨(m)": round(ln_adjacent, 3),
                        "跨度类型": l0_type,
                        "修正值(kN·m)": round(reduction, 3),
                        "支座边缘弯矩M'(kN·m)": round(M_face, 3),
                        "修正规则": rule,
                    }
                )

    return pd.DataFrame(rows)


def calculate_support_face_moment_envelope(support_face_case_df):
    rows = []
    for position in support_face_case_df["位置"].unique():
        df = support_face_case_df[support_face_case_df["位置"] == position]
        min_row = df.loc[df["支座边缘弯矩M'(kN·m)"].idxmin()]
        max_row = df.loc[df["支座边缘弯矩M'(kN·m)"].idxmax()]
        rows.append(
            {
                "位置": position,
                "支座": min_row["支座"],
                "边缘": min_row["边缘"],
                "最大弯矩Mmax(kN·m)": round(max_row["支座边缘弯矩M'(kN·m)"], 3),
                "最小弯矩Mmin(kN·m)": round(min_row["支座边缘弯矩M'(kN·m)"], 3),
                "控制工况": min_row["工况"],
                "修正规则": min_row["修正规则"],
            }
        )
    return pd.DataFrame(rows)


# ============================================================
# 7. T形截面翼缘宽度
# ============================================================


def calculate_flange_widths(span_result, h0_mm):
    params = get_secondary_basic_params()
    b_m = params["b_mm"] / 1000
    hf_m = params["slab_h_mm"] / 1000
    h0_m = h0_mm / 1000
    spacing_m = params["tributary_width_m"]
    sn_m = max(spacing_m - b_m, 0)

    height_ratio = hf_m / h0_m if h0_m > 0 else 0
    if height_ratio >= 0.1:
        height_limit = None
        height_rule = "hf'/h0 ≥ 0.1，翼缘高度不控制"
    else:
        height_limit = b_m + 12 * hf_m
        height_rule = "hf'/h0 < 0.1，取 b+12hf' 限制"

    def calc_one(name, l0_m):
        by_span = l0_m / 3
        by_spacing = b_m + sn_m
        limits = [by_span, by_spacing]
        if height_limit is not None:
            limits.append(height_limit)
        bf = min(limits)
        return {
            "位置": name,
            "l0/3(mm)": round(by_span * 1000, 1),
            "b+sn(mm)": round(by_spacing * 1000, 1),
            "翼缘高度条件": height_rule,
            "高度条件限值(mm)": "-" if height_limit is None else round(height_limit * 1000, 1),
            "bf'(mm)": round(bf * 1000, 1),
        }

    table = pd.DataFrame(
        [
            calc_one("边跨跨中", span_result["edge_l0_m"]),
            calc_one("中间跨跨中", span_result["middle_l0_m"]),
        ]
    )

    return {
        "edge_bf_mm": float(table.loc[table["位置"] == "边跨跨中", "bf'(mm)"].iloc[0]),
        "middle_bf_mm": float(table.loc[table["位置"] == "中间跨跨中", "bf'(mm)"].iloc[0]),
        "table": table,
    }


# ============================================================
# 8. 正截面 As 计算
# ============================================================


def calculate_rectangular_flexural_as(M_kNm, b_mm, h0_mm):
    params = get_secondary_basic_params()
    fc = params["fc"]
    fy = params["fy"]
    gamma_d = params["gamma_d"]

    M_Nmm = gamma_d * abs(M_kNm) * 1_000_000
    alpha_s = M_Nmm / (fc * b_mm * h0_mm**2)

    if alpha_s >= 0.5:
        return {
            "截面类型": "矩形截面",
            "αs": alpha_s,
            "ξ": None,
            "As(mm²)": None,
            "状态": "截面不足或超筋",
        }

    xi = 1 - math.sqrt(1 - 2 * alpha_s)
    As = xi * fc * b_mm * h0_mm / fy
    return {
        "截面类型": "矩形截面",
        "αs": alpha_s,
        "ξ": xi,
        "As(mm²)": As,
        "状态": "正常",
    }


def calculate_t_section_flexural_as(M_kNm, bf_mm, h0_mm):
    params = get_secondary_basic_params()
    b_mm = params["b_mm"]
    hf_mm = params["slab_h_mm"]
    fc = params["fc"]
    fy = params["fy"]
    gamma_d = params["gamma_d"]

    M_Nmm = gamma_d * abs(M_kNm) * 1_000_000
    M_flange_limit = fc * bf_mm * hf_mm * (h0_mm - hf_mm / 2)

    if M_Nmm <= M_flange_limit:
        alpha_s = M_Nmm / (fc * bf_mm * h0_mm**2)
        if alpha_s >= 0.5:
            return {
                "截面类型": "第一类T形截面",
                "αs": alpha_s,
                "ξ": None,
                "As(mm²)": None,
                "状态": "截面不足或超筋",
            }
        xi = 1 - math.sqrt(1 - 2 * alpha_s)
        As = xi * fc * bf_mm * h0_mm / fy
        return {
            "截面类型": "第一类T形截面",
            "αs": alpha_s,
            "ξ": xi,
            "As(mm²)": As,
            "状态": "翼缘受压区内，按bf'矩形截面计算",
        }

    # 第二类T形截面
    flange_force = fc * (bf_mm - b_mm) * hf_mm
    M_remaining = M_Nmm - flange_force * (h0_mm - hf_mm / 2)
    alpha_s = M_remaining / (fc * b_mm * h0_mm**2)

    if alpha_s >= 0.5:
        return {
            "截面类型": "第二类T形截面",
            "αs": alpha_s,
            "ξ": None,
            "As(mm²)": None,
            "状态": "截面不足或超筋",
        }

    xi = 1 - math.sqrt(1 - 2 * alpha_s)
    As = (flange_force + xi * fc * b_mm * h0_mm) / fy
    return {
        "截面类型": "第二类T形截面",
        "αs": alpha_s,
        "ξ": xi,
        "As(mm²)": As,
        "状态": "中和轴进入梁肋，按第二类T形截面计算",
    }


def get_group_mid_moment(moment_envelope_df, positions):
    df = moment_envelope_df[moment_envelope_df["位置"].isin(positions)]
    row = df.loc[df["最大弯矩Mmax(kN·m)"].idxmax()]
    return row["最大弯矩Mmax(kN·m)"], row["位置"]


def get_group_support_face_moment(support_face_envelope_df, positions):
    df = support_face_envelope_df[support_face_envelope_df["位置"].isin(positions)]
    row = df.loc[df["最小弯矩Mmin(kN·m)"].idxmin()]
    return row["最小弯矩Mmin(kN·m)"], row["位置"]


def calculate_flexural_as_table(moment_envelope_df, support_face_envelope_df, flange_result, h0_mm):
    params = get_secondary_basic_params()
    b_mm = params["b_mm"]

    groups = [
        {"计算截面": "边跨中1", "类型": "跨中正弯矩", "positions": ["1", "5"], "bf": flange_result["edge_bf_mm"]},
        {"计算截面": "支座B", "类型": "支座负弯矩", "positions": ["B左边缘", "B右边缘", "E左边缘", "E右边缘"], "bf": None},
        {"计算截面": "中间跨中2", "类型": "跨中正弯矩", "positions": ["2", "4"], "bf": flange_result["middle_bf_mm"]},
        {"计算截面": "支座C", "类型": "支座负弯矩", "positions": ["C左边缘", "C右边缘", "D左边缘", "D右边缘"], "bf": None},
        {"计算截面": "中间跨中3", "类型": "跨中正弯矩", "positions": ["3"], "bf": flange_result["middle_bf_mm"]},
    ]

    rows = []
    for group in groups:
        if group["类型"] == "跨中正弯矩":
            M, control_pos = get_group_mid_moment(moment_envelope_df, group["positions"])
            result = calculate_t_section_flexural_as(M, group["bf"], h0_mm)
            width_text = group["bf"]
        else:
            M, control_pos = get_group_support_face_moment(support_face_envelope_df, group["positions"])
            result = calculate_rectangular_flexural_as(M, b_mm, h0_mm)
            width_text = b_mm

        rows.append(
            {
                "计算截面": group["计算截面"],
                "内力类型": group["类型"],
                "控制截面": control_pos,
                "M或M'(kN·m)": round(abs(M), 3),
                "b或bf'(mm)": round(width_text, 1),
                "h0(mm)": round(h0_mm, 1),
                "截面类型": result["截面类型"],
                "αs": "-" if result["αs"] is None else round(result["αs"], 4),
                "ξ": "-" if result["ξ"] is None else round(result["ξ"], 4),
                "As(mm²)": "-" if result["As(mm²)"] is None else round(result["As(mm²)"], 1),
                "状态": result["状态"],
            }
        )

    return pd.DataFrame(rows)


# ============================================================
# 9. 斜截面 Asv/s 计算
# ============================================================


def calculate_shear_reinforcement_table(shear_envelope_df, h0_mm):
    params = get_secondary_basic_params()
    b_mm = params["b_mm"]
    fc = params["fc"]
    fyv = params["fyv"]
    gamma_d = params["gamma_d"]

    # HPB300箍筋最小配箍率
    rho_sv_min = 0.0012
    asv_s_min = rho_sv_min * b_mm

    rows = []
    for _, row in shear_envelope_df.iterrows():
        V = abs(float(row["绝对值控制剪力(kN)"]))
        gammaV_N = gamma_d * V * 1000
        section_limit_N = 0.25 * fc * b_mm * h0_mm
        Vc_N = 0.07 * fc * b_mm * h0_mm

        if gammaV_N <= Vc_N:
            asv_s_calc = 0.0
            status = "混凝土抗剪满足，按最小配箍率控制"
        else:
            asv_s_calc = (gammaV_N - Vc_N) / (1.25 * fyv * h0_mm)
            status = "计算配箍控制" if asv_s_calc > asv_s_min else "最小配箍率控制"

        asv_s_required = max(asv_s_calc, asv_s_min)

        if gammaV_N > section_limit_N:
            section_status = "截面尺寸不满足"
        else:
            section_status = "截面尺寸满足"

        rows.append(
            {
                "计算截面": row["位置"],
                "V(kN)": round(V, 3),
                "γdV(N)": round(gammaV_N, 1),
                "0.25fcbh0(N)": round(section_limit_N, 1),
                "截面尺寸验算": section_status,
                "Vc=0.07fcbh0(N)": round(Vc_N, 1),
                "Asv/s计算(mm²/mm)": round(asv_s_calc, 4),
                "Asv/s最小(mm²/mm)": round(asv_s_min, 4),
                "Asv/s采用(mm²/mm)": round(asv_s_required, 4),
                "控制情况": status,
            }
        )

    return pd.DataFrame(rows)


# ============================================================
# 10. 绘图
# ============================================================


def make_positions(spans):
    xs = [0.0]
    for s in spans:
        xs.append(xs[-1] + s)
    return xs


def draw_secondary_beam_calculation_diagram(span_result, load_result):
    spans = span_result["spans_l0"]
    xs = make_positions(spans)
    fig, ax = plt.subplots(figsize=(11.5, 2.8))

    ax.plot([xs[0], xs[-1]], [0, 0], color="black", linewidth=2.0)
    for i, x in enumerate(xs):
        ax.plot(x, 0, marker="^", markersize=9, color="black")
        ax.text(x, -0.25, chr(ord("A") + i), ha="center", va="top", fontsize=10)

    arrow_count = 26
    for i in range(arrow_count):
        x = xs[0] + (xs[-1] - xs[0]) * (i + 0.5) / arrow_count
        ax.arrow(x, 0.95, 0, -0.55, head_width=0.05, head_length=0.08, length_includes_head=True, color="black")

    ax.text((xs[0] + xs[-1]) / 2, 1.13, f"g'={load_result['g_equiv']:.3f} kN/m，q'={load_result['q_equiv']:.3f} kN/m", ha="center", fontsize=10)

    for i, span in enumerate(spans):
        mid = (xs[i] + xs[i + 1]) / 2
        ax.text(mid, -0.55, f"l0={span:.3f}m", ha="center", fontsize=9)
        ax.plot([xs[i], xs[i + 1]], [-0.42, -0.42], color="black", linewidth=0.8)

    ax.text((xs[0] + xs[-1]) / 2, -0.92, "五跨连续次梁计算简图", ha="center", fontsize=10)
    ax.set_xlim(xs[0] - 0.5, xs[-1] + 0.5)
    ax.set_ylim(-1.15, 1.4)
    ax.axis("off")
    return fig


def draw_moment_envelope(moment_case_df, support_face_case_df, moment_envelope_df, support_face_envelope_df, span_result):
    spans = span_result["spans_l0"]
    xs = make_positions(spans)
    support_b = span_result["support_width_m"]
    half_b = support_b / 2

    support_faces = {
        "B左边缘": xs[1] - half_b,
        "B右边缘": xs[1] + half_b,
        "C左边缘": xs[2] - half_b,
        "C右边缘": xs[2] + half_b,
        "D左边缘": xs[3] - half_b,
        "D右边缘": xs[3] + half_b,
        "E左边缘": xs[4] - half_b,
        "E右边缘": xs[4] + half_b,
    }

    span_sections = [
        (0, xs[0], None, (xs[0] + support_faces["B左边缘"]) / 2, "1", support_faces["B左边缘"], "B左边缘"),
        (1, support_faces["B右边缘"], "B右边缘", (support_faces["B右边缘"] + support_faces["C左边缘"]) / 2, "2", support_faces["C左边缘"], "C左边缘"),
        (2, support_faces["C右边缘"], "C右边缘", (support_faces["C右边缘"] + support_faces["D左边缘"]) / 2, "3", support_faces["D左边缘"], "D左边缘"),
        (3, support_faces["D右边缘"], "D右边缘", (support_faces["D右边缘"] + support_faces["E左边缘"]) / 2, "4", support_faces["E左边缘"], "E左边缘"),
        (4, support_faces["E右边缘"], "E右边缘", (support_faces["E右边缘"] + xs[5]) / 2, "5", xs[5], None),
    ]

    def mid_m(case, pos):
        df = moment_case_df[(moment_case_df["工况"] == case) & (moment_case_df["位置"] == pos)]
        return 0.0 if df.empty else float(df["M(kN·m)"].iloc[0])

    def face_m(case, pos):
        if pos is None:
            return 0.0
        df = support_face_case_df[(support_face_case_df["工况"] == case) & (support_face_case_df["位置"] == pos)]
        return 0.0 if df.empty else float(df["支座边缘弯矩M'(kN·m)"].iloc[0])

    fig, ax = plt.subplots(figsize=(12, 5.2))
    ax.axhline(0, color="black", linewidth=1.2)

    plot_sign = -1.0
    all_y = [0.0]
    first_max = True
    first_min = True
    case_names = list(moment_case_df["工况"].unique())

    for _, x0, left_face, xm, mid_pos, x2, right_face in span_sections:
        x_grid = np.linspace(x0, x2, 80)
        curves = []
        for case in case_names:
            pts_x = np.array([x0, xm, x2])
            pts_m = np.array([face_m(case, left_face), mid_m(case, mid_pos), face_m(case, right_face)])
            try:
                coef = np.polyfit(pts_x, pts_m, 2)
                m_grid = coef[0] * x_grid**2 + coef[1] * x_grid + coef[2]
            except Exception:
                m_grid = np.interp(x_grid, pts_x, pts_m)
            curves.append(m_grid)

        curves = np.vstack(curves)
        mmax = curves.max(axis=0)
        mmin = curves.min(axis=0)
        y_max = plot_sign * mmax
        y_min = plot_sign * mmin
        all_y.extend(y_max.tolist() + y_min.tolist())

        ax.plot(x_grid, y_max, color="black", linewidth=1.8, label="最大弯矩包络" if first_max else None)
        ax.plot(x_grid, y_min, color="black", linewidth=1.8, linestyle="--", label="最小弯矩包络" if first_min else None)
        first_max = False
        first_min = False

    # 支座中心线负弯矩峰值
    for support, idx in [("B", 1), ("C", 2), ("D", 3), ("E", 4)]:
        df_center = moment_envelope_df[moment_envelope_df["位置"] == support]
        if df_center.empty:
            continue
        Mc = float(df_center["最小弯矩Mmin(kN·m)"].iloc[0])
        y = plot_sign * Mc
        x = xs[idx]
        all_y.append(y)
        ax.plot([x, x], [0, y], color="black", linewidth=0.9)
        ax.plot(x, y, marker="o", color="black")
        ax.text(x, y, f"{support}\n{abs(Mc):.2f}", ha="center", va="bottom", fontsize=8)

    for i, x in enumerate(xs):
        ax.axvline(x, color="gray", linestyle="--", linewidth=0.6)
        ax.text(x, 0, chr(ord("A") + i), ha="center", va="bottom", fontsize=10)

    ymin = min(all_y)
    ymax = max(all_y)
    margin = 0.15 * (ymax - ymin + 1)
    ax.set_xlim(xs[0] - 0.4, xs[-1] + 0.4)
    ax.set_ylim(ymin - margin, ymax + margin)
    ax.set_title("次梁弯矩包络图")
    ax.set_xlabel("按弯矩计算跨度 l0 绘制")
    ax.set_ylabel("正弯矩向下，负弯矩向上")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="best")
    return fig


def draw_shear_envelope(shear_case_df, shear_envelope_df, span_result):
    spans = span_result["spans_ln"]
    xs = make_positions(spans)

    section_pos = {
        "A": xs[0],
        "B左": xs[1] - 0.03,
        "B右": xs[1] + 0.03,
        "C左": xs[2] - 0.03,
        "C右": xs[2] + 0.03,
        "D左": xs[3] - 0.03,
        "D右": xs[3] + 0.03,
        "E左": xs[4] - 0.03,
        "E右": xs[4] + 0.03,
        "F": xs[5],
    }

    span_ends = [
        ("A", "B左"),
        ("B右", "C左"),
        ("C右", "D左"),
        ("D右", "E左"),
        ("E右", "F"),
    ]

    def get_v(case, pos):
        df = shear_case_df[(shear_case_df["工况"] == case) & (shear_case_df["位置"] == pos)]
        return 0.0 if df.empty else float(df["V(kN)"].iloc[0])

    fig, ax = plt.subplots(figsize=(12, 4.6))
    ax.axhline(0, color="black", linewidth=1.2)
    all_y = [0.0]
    first_max = True
    first_min = True
    case_names = list(shear_case_df["工况"].unique())

    for left, right in span_ends:
        x0 = section_pos[left]
        x1 = section_pos[right]
        x_grid = np.linspace(x0, x1, 40)
        curves = []
        for case in case_names:
            v0 = get_v(case, left)
            v1 = get_v(case, right)
            curves.append(np.interp(x_grid, [x0, x1], [v0, v1]))
        curves = np.vstack(curves)
        vmax = curves.max(axis=0)
        vmin = curves.min(axis=0)
        all_y.extend(vmax.tolist() + vmin.tolist())
        ax.plot(x_grid, vmax, color="black", linewidth=1.8, label="最大剪力包络" if first_max else None)
        ax.plot(x_grid, vmin, color="black", linewidth=1.8, linestyle="--", label="最小剪力包络" if first_min else None)
        first_max = False
        first_min = False

    # 支座跳变线
    for left, right in [("B左", "B右"), ("C左", "C右"), ("D左", "D右"), ("E左", "E右")]:
        xl = section_pos[left]
        xr = section_pos[right]
        xmid = (xl + xr) / 2
        df_l = shear_envelope_df[shear_envelope_df["位置"] == left]
        df_r = shear_envelope_df[shear_envelope_df["位置"] == right]
        if df_l.empty or df_r.empty:
            continue
        vl_max = float(df_l["最大剪力Vmax(kN)"].iloc[0])
        vr_max = float(df_r["最大剪力Vmax(kN)"].iloc[0])
        vl_min = float(df_l["最小剪力Vmin(kN)"].iloc[0])
        vr_min = float(df_r["最小剪力Vmin(kN)"].iloc[0])
        ax.plot([xmid, xmid], [vl_max, vr_max], color="black", linewidth=0.9)
        ax.plot([xmid, xmid], [vl_min, vr_min], color="black", linewidth=0.9, linestyle="--")

    for _, row in shear_envelope_df.iterrows():
        pos = row["位置"]
        x = section_pos.get(pos, None)
        if x is None:
            continue
        vmax = float(row["最大剪力Vmax(kN)"])
        vmin = float(row["最小剪力Vmin(kN)"])
        ax.plot(x, vmax, marker="o", color="black", markersize=4)
        ax.plot(x, vmin, marker="o", color="black", markersize=4)
        ax.text(x, vmax, f"{pos}\n{vmax:.2f}", ha="center", va="bottom", fontsize=7)
        ax.text(x, vmin, f"{vmin:.2f}", ha="center", va="top", fontsize=7)

    for i, x in enumerate(xs):
        ax.axvline(x, color="gray", linestyle="--", linewidth=0.6)
        ax.text(x, 0, chr(ord("A") + i), ha="center", va="bottom", fontsize=10)

    ymin = min(all_y)
    ymax = max(all_y)
    margin = 0.18 * (ymax - ymin + 1)
    ax.set_xlim(xs[0] - 0.4, xs[-1] + 0.4)
    ax.set_ylim(ymin - margin, ymax + margin)
    ax.set_title("次梁剪力包络图")
    ax.set_xlabel("按净跨 ln 绘制")
    ax.set_ylabel("V / kN")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="best")
    return fig


# ============================================================
# 11. 计算书说明
# ============================================================


def build_secondary_beam_note(load_result, span_result, flange_result, flexural_as_df, shear_asv_df, h0_mm, a_mm):
    return (
        "次梁按五跨连续梁计算，恒荷载满布，活荷载按最不利布置，内力系数沿用五跨连续梁均布荷载系数表。"
        f"次梁恒载标准值gk={load_result['gk']:.3f}kN/m，活载标准值qk={load_result['qk']:.3f}kN/m。"
        f"恒载设计值g={load_result['g']:.3f}kN/m，活载设计值q={load_result['q']:.3f}kN/m。"
        f"次梁采用折算荷载g'=g+1/4q={load_result['g_equiv']:.3f}kN/m，q'=3/4q={load_result['q_equiv']:.3f}kN/m。"
        f"边跨计算跨度l01={span_result['edge_l0_m']:.3f}m，中跨计算跨度l02={span_result['middle_l0_m']:.3f}m；剪力计算采用净跨。"
        "支座负弯矩配筋采用支座边缘弯矩，按同一工况下支座中心线弯矩与支座剪力修正。"
        f"正截面计算取a={a_mm:.1f}mm，h0={h0_mm:.1f}mm。"
        f"边跨T形截面翼缘计算宽度bf'={flange_result['edge_bf_mm']:.1f}mm，中跨bf'={flange_result['middle_bf_mm']:.1f}mm。"
        "跨中正弯矩按T形截面计算，支座负弯矩按矩形截面计算；斜截面暂不考虑弯起钢筋抗剪作用，受剪承载力由混凝土和箍筋承担。"
    )


# ============================================================
# 12. 页面渲染
# ============================================================


def render_secondary_beam_page():
    st.caption("次梁计算模块：只输出 As 与 Asv/s，不自动配置具体钢筋。")

    params = get_secondary_basic_params()

    st.markdown("#### 计算控制参数")
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        include_side_plaster = st.checkbox("计入次梁两侧粉刷", value=True)
    with col2:
        steel_layer_mode = st.selectbox("h0估算", ["一层钢筋：a=c+10", "两层钢筋：a=c+35", "自定义a"], index=0)
    with col3:
        custom_a_mm = st.number_input("自定义 a / mm", value=float(params["cover_mm"] + 10), min_value=20.0, max_value=120.0, step=1.0)
    with col4:
        gamma_d_input = st.number_input("结构系数 γd", value=float(params["gamma_d"]), min_value=1.0, max_value=2.0, step=0.05)

    # 本页面允许临时覆盖γd，不写回全局参数
    params["gamma_d"] = gamma_d_input
    a_mm, h0_mm = get_effective_depth(params["h_mm"], params["cover_mm"], steel_layer_mode, custom_a_mm)

    if h0_mm <= 0:
        st.error("h0≤0，请检查截面高度和a值。")
        return

    load_result = calculate_secondary_beam_load(include_side_plaster=include_side_plaster)
    # 若用户临时改γd，只影响承载力计算，不影响荷载和内力。
    span_result = calculate_secondary_beam_spans()

    st.divider()

    st.markdown("#### 1. 次梁计算简图")
    st.pyplot(draw_secondary_beam_calculation_diagram(span_result, load_result))

    st.markdown("#### 2. 荷载计算")
    st.dataframe(load_result["table"], use_container_width=True, hide_index=True)

    st.markdown("#### 3. 计算跨度")
    st.dataframe(span_result["table"], use_container_width=True, hide_index=True)

    st.markdown("#### 4. 弯矩计算表")
    moment_case_df = calculate_moment_case_table(load_result, span_result)
    st.dataframe(moment_case_df, use_container_width=True, hide_index=True)

    st.markdown("#### 5. 弯矩包络表")
    moment_envelope_df = calculate_moment_envelope(moment_case_df)
    st.dataframe(moment_envelope_df, use_container_width=True, hide_index=True)

    st.markdown("#### 6. 剪力计算表")
    shear_case_df = calculate_shear_case_table(load_result, span_result)
    st.dataframe(shear_case_df, use_container_width=True, hide_index=True)

    st.markdown("#### 7. 剪力包络表")
    shear_envelope_df = calculate_shear_envelope(shear_case_df)
    st.dataframe(shear_envelope_df, use_container_width=True, hide_index=True)

    st.markdown("#### 8. 支座边缘弯矩修正")
    support_face_case_df = calculate_support_face_moment_case_table(moment_case_df, shear_case_df, span_result)
    st.dataframe(support_face_case_df, use_container_width=True, hide_index=True)

    st.markdown("#### 9. 支座边缘弯矩包络")
    support_face_envelope_df = calculate_support_face_moment_envelope(support_face_case_df)
    st.dataframe(support_face_envelope_df, use_container_width=True, hide_index=True)

    st.markdown("#### 10. 弯矩包络图")
    st.pyplot(draw_moment_envelope(moment_case_df, support_face_case_df, moment_envelope_df, support_face_envelope_df, span_result))

    st.markdown("#### 11. 剪力包络图")
    st.pyplot(draw_shear_envelope(shear_case_df, shear_envelope_df, span_result))

    st.markdown("#### 12. T形截面翼缘计算宽度")
    flange_result = calculate_flange_widths(span_result, h0_mm)
    st.dataframe(flange_result["table"], use_container_width=True, hide_index=True)

    st.markdown("#### 13. 正截面 As 计算")
    flexural_as_df = calculate_flexural_as_table(moment_envelope_df, support_face_envelope_df, flange_result, h0_mm)
    st.dataframe(flexural_as_df, use_container_width=True, hide_index=True)

    st.markdown("#### 14. 斜截面 Asv/s 计算")
    shear_asv_df = calculate_shear_reinforcement_table(shear_envelope_df, h0_mm)
    st.dataframe(shear_asv_df, use_container_width=True, hide_index=True)

    st.markdown("#### 15. 计算书说明")
    note = build_secondary_beam_note(load_result, span_result, flange_result, flexural_as_df, shear_asv_df, h0_mm, a_mm)
    st.text_area("可复制到计算书", value=note, height=180)

    if st.button("保存次梁计算结果", type="primary"):
        st.session_state["secondary_beam_load_result"] = load_result
        st.session_state["secondary_beam_span_result"] = span_result
        st.session_state["secondary_beam_moment_case_table"] = moment_case_df
        st.session_state["secondary_beam_moment_envelope_table"] = moment_envelope_df
        st.session_state["secondary_beam_shear_case_table"] = shear_case_df
        st.session_state["secondary_beam_shear_envelope_table"] = shear_envelope_df
        st.session_state["secondary_beam_support_face_case_table"] = support_face_case_df
        st.session_state["secondary_beam_support_face_envelope_table"] = support_face_envelope_df
        st.session_state["secondary_beam_flange_table"] = flange_result["table"]
        st.session_state["secondary_beam_flexural_as_table"] = flexural_as_df
        st.session_state["secondary_beam_shear_asv_table"] = shear_asv_df
        st.session_state["secondary_beam_note"] = note
        st.session_state["secondary_beam_confirmed"] = True
        st.success("次梁计算结果已保存，可用于后续主梁计算。")
