# plate_module.py
# 板计算模块：弹性连续板内力系数法 + 支座边缘弯矩修正 + As面积计算
# 本版只输出钢筋面积 As，不输出具体钢筋直径、间距、分离式配筋、负筋伸入长度或构造配筋。

import math
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

from data_defaults import MIN_REINFORCEMENT_RATIO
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
# 1. 五跨连续板内力系数
# ============================================================
# 弯矩：M = αg·g·l0² + αq·q·l0²
# 剪力：V = βg·g·ln + βq·q·ln
# M1~M5 为跨中；MB~ME 为支座中心线处弯矩。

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
        "shear": FULL_LOAD_COEFFICIENTS["shear"],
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
    "M1": {"display": "1", "position": "第一跨跨中", "span_index": 0},
    "M2": {"display": "2", "position": "第二跨跨中", "span_index": 1},
    "M3": {"display": "3", "position": "第三跨跨中", "span_index": 2},
    "M4": {"display": "4", "position": "第四跨跨中", "span_index": 3},
    "M5": {"display": "5", "position": "第五跨跨中", "span_index": 4},
    "MB": {"display": "B", "position": "第一内支座中心线", "span_index": 0},
    "MC": {"display": "C", "position": "第二内支座中心线", "span_index": 1},
    "MD": {"display": "D", "position": "第三内支座中心线", "span_index": 2},
    "ME": {"display": "E", "position": "第四内支座中心线", "span_index": 4},
}

SHEAR_LOCATION_INFO = {
    "VA": {"display": "VA", "position": "A支座"},
    "VB_left": {"display": "VB左", "position": "B支座左侧"},
    "VB_right": {"display": "VB右", "position": "B支座右侧"},
    "VC_left": {"display": "VC左", "position": "C支座左侧"},
    "VC_right": {"display": "VC右", "position": "C支座右侧"},
    "VD_left": {"display": "VD左", "position": "D支座左侧"},
    "VD_right": {"display": "VD右", "position": "D支座右侧"},
    "VE_left": {"display": "VE左", "position": "E支座左侧"},
    "VE_right": {"display": "VE右", "position": "E支座右侧"},
    "VF": {"display": "VF", "position": "F支座"},
}


# ============================================================
# 2. 工具函数
# ============================================================

def make_positions(lengths):
    xs = [0.0]
    for length in lengths:
        xs.append(xs[-1] + float(length))
    return xs


def get_slab_min_reinforcement_ratio():
    material = get_material_data()
    grade = material.get("slab_rebar_grade", "HPB300")
    if str(grade).upper() == "HRB335":
        return MIN_REINFORCEMENT_RATIO.get("HRB335_slab", 0.0020)
    return MIN_REINFORCEMENT_RATIO.get("HPB300_slab", 0.0025)


# ============================================================
# 3. 荷载计算
# ============================================================

def calculate_plate_load(use_general_live_load=True, use_equivalent_load=True, load_level="design"):
    project = get_project_data()
    load = get_load_data()
    factors = get_factor_data()

    slab_h_m = project["slab_thickness_mm"] / 1000

    slab_self_weight = load["rc_unit_weight_kN_m3"] * slab_h_m
    terrazzo_load = load["terrazzo_load_kN_m2"]
    plaster_load = load["plaster_unit_weight_kN_m3"] * load["plaster_thickness_m"]

    gk = slab_self_weight + terrazzo_load + plaster_load
    qk = load["live_load_kN_m2"]

    gamma0 = factors["gamma0"]
    gammaG = factors["gammaG_unfavorable"]

    if use_general_live_load:
        gammaQ = factors["gammaQ_general"]
        live_type = "一般可变荷载 γQ1"
    else:
        gammaQ = factors["gammaQ_controlled"]
        live_type = "可控制可变荷载 γQ2"

    gd = gamma0 * gammaG * gk
    qd = gamma0 * gammaQ * qk

    if load_level == "design":
        base_g = gd
        base_q = qd
        load_level_note = "内力计算采用设计值"
    else:
        base_g = gk
        base_q = qk
        load_level_note = "内力计算采用标准值"

    if use_equivalent_load:
        g = base_g + 0.5 * base_q
        q = 0.5 * base_q
        equivalent_note = "采用板折算荷载：g'=g+0.5q，q'=0.5q"
    else:
        g = base_g
        q = base_q
        equivalent_note = "未采用折算荷载：g'=g，q'=q"

    table = pd.DataFrame(
        [
            ["板自重", f'{load["rc_unit_weight_kN_m3"]}×{slab_h_m:.3f}', slab_self_weight, "kN/m²"],
            ["水磨石面层", "任务书给定", terrazzo_load, "kN/m²"],
            ["石灰砂浆抹面", f'{load["plaster_unit_weight_kN_m3"]}×{load["plaster_thickness_m"]:.3f}', plaster_load, "kN/m²"],
            ["恒荷载标准值 gk", "板自重+面层+抹面", gk, "kN/m²"],
            ["活荷载标准值 qk", "任务书给定", qk, "kN/m²"],
            ["恒荷载设计值 gd", "γ0×γG×gk", gd, "kN/m²"],
            ["活荷载设计值 qd", f"γ0×γQ×qk，{live_type}", qd, "kN/m²"],
            ["内力计算基本恒载 g", load_level_note, base_g, "kN/m²"],
            ["内力计算基本活载 q", load_level_note, base_q, "kN/m²"],
            ["折算后恒载 g'", "g+0.5q" if use_equivalent_load else "g", g, "kN/m²"],
            ["折算后活载 q'", "0.5q" if use_equivalent_load else "q", q, "kN/m²"],
        ],
        columns=["项目", "计算式", "结果", "单位"],
    )
    table["结果"] = table["结果"].round(3)

    return {
        "gk": gk,
        "qk": qk,
        "gd": gd,
        "qd": qd,
        "base_g": base_g,
        "base_q": base_q,
        "g": g,
        "q": q,
        "live_type": live_type,
        "load_level_note": load_level_note,
        "equivalent_note": equivalent_note,
        "table": table,
    }


# ============================================================
# 4. 弹性方法计算跨度
# ============================================================

def calculate_plate_spans():
    """
    按弹性方法计算板弯矩计算跨度与剪力计算净跨。

    弯矩计算跨度 l0：
    一般取支座中心线间距离 lc；当板支座宽度 b>0.1lc 时，取 l0=1.1ln。

    本题边跨不直接取 2000，也不取 1940 作为弯矩计算跨度；
    程序按输入参数先算 ln、lc，再按 b>0.1lc 自动判断 l0。
    """
    project = get_project_data()
    layout_scheme = st.session_state.get("layout_scheme", None)

    if layout_scheme is None:
        center_span_m = project.get("slab_span_m", 2.0)
        source = "未应用结构布置方案，暂按默认板跨2.0m计算"
    else:
        center_span_m = float(layout_scheme["板跨/次梁间距(m)"])
        source = f"读取结构布置方案 {layout_scheme['方案']}"

    center_span_mm = center_span_m * 1000
    slab_bearing_mm = project["slab_bearing_length_mm"]
    secondary_beam_b_mm = project["secondary_beam_b_mm"]
    half_secondary_beam_b_mm = secondary_beam_b_mm / 2

    # 边跨：净跨为墙内边缘至次梁边缘
    edge_ln_mm = center_span_mm - slab_bearing_mm - half_secondary_beam_b_mm

    # 边跨支座中心线距离只用于判断，不作为最终强行绘图跨度。
    edge_lc_mm = edge_ln_mm + slab_bearing_mm / 2 + half_secondary_beam_b_mm

    edge_b_check_mm = max(slab_bearing_mm, secondary_beam_b_mm)
    if edge_b_check_mm > 0.1 * edge_lc_mm:
        edge_l0_mm = 1.1 * edge_ln_mm
        edge_rule = "b_check > 0.1lc，取 l0=1.1ln"
        edge_l0_type = "1.1ln"
    else:
        edge_l0_mm = edge_lc_mm
        edge_rule = "b_check ≤ 0.1lc，取 l0=lc"
        edge_l0_type = "lc"

    # 中跨：两端均为次梁
    middle_lc_mm = center_span_mm
    middle_ln_mm = middle_lc_mm - secondary_beam_b_mm
    middle_b_check_mm = secondary_beam_b_mm

    if middle_b_check_mm > 0.1 * middle_lc_mm:
        middle_l0_mm = 1.1 * middle_ln_mm
        middle_rule = "b > 0.1lc，取 l0=1.1ln"
        middle_l0_type = "1.1ln"
    else:
        middle_l0_mm = middle_lc_mm
        middle_rule = "b ≤ 0.1lc，取 l0=lc"
        middle_l0_type = "lc"

    moment_spans = [
        edge_l0_mm / 1000,
        middle_l0_mm / 1000,
        middle_l0_mm / 1000,
        middle_l0_mm / 1000,
        edge_l0_mm / 1000,
    ]

    shear_spans = [
        edge_ln_mm / 1000,
        middle_ln_mm / 1000,
        middle_ln_mm / 1000,
        middle_ln_mm / 1000,
        edge_ln_mm / 1000,
    ]

    table = pd.DataFrame(
        [
            [
                "边跨",
                round(edge_ln_mm, 1),
                round(edge_lc_mm, 1),
                round(edge_b_check_mm, 1),
                round(0.1 * edge_lc_mm, 1),
                edge_rule,
                round(edge_l0_mm, 1),
            ],
            [
                "中跨",
                round(middle_ln_mm, 1),
                round(middle_lc_mm, 1),
                round(middle_b_check_mm, 1),
                round(0.1 * middle_lc_mm, 1),
                middle_rule,
                round(middle_l0_mm, 1),
            ],
        ],
        columns=[
            "位置",
            "ln净跨(mm)",
            "lc支座中心距(mm)",
            "b_check(mm)",
            "0.1lc(mm)",
            "取值规则",
            "l0弯矩计算跨度(mm)",
        ],
    )

    return {
        "source": source,
        "center_span_m": center_span_m,
        "edge_l0_m": edge_l0_mm / 1000,
        "middle_l0_m": middle_l0_mm / 1000,
        "edge_ln_m": edge_ln_mm / 1000,
        "middle_ln_m": middle_ln_mm / 1000,
        "edge_lc_m": edge_lc_mm / 1000,
        "middle_lc_m": middle_lc_mm / 1000,
        "edge_l0_type": edge_l0_type,
        "middle_l0_type": middle_l0_type,
        "support_width_m": secondary_beam_b_mm / 1000,
        "moment_spans": moment_spans,
        "shear_spans": shear_spans,
        "spans": moment_spans,
        "net_spans": shear_spans,
        "table": table,
    }


def get_moment_span_for_location(location, span_result):
    info = MOMENT_LOCATION_INFO[location]
    span_index = info["span_index"]
    return span_result["moment_spans"][span_index]


def get_shear_span_for_location(location, span_result):
    # 剪力计算采用净跨。端跨 VA、VB左、VE右、VF 用边跨净跨；其余用中跨净跨。
    if location in ["VA", "VB_left", "VE_right", "VF"]:
        return span_result["edge_ln_m"]
    return span_result["middle_ln_m"]


# ============================================================
# 5. 弯矩、剪力与支座边缘弯矩
# ============================================================

def calculate_moment_case_table(load_result, span_result):
    g = load_result["g"]
    q = load_result["q"]
    rows = []

    for case in LIVE_LOAD_CASES:
        for loc in MOMENT_LOCATIONS:
            l0 = get_moment_span_for_location(loc, span_result)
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
                    "αg": alpha_g,
                    "αq": alpha_q,
                    "l0(m)": round(l0, 3),
                    "Mg(kN·m/m)": round(Mg, 3),
                    "Mq(kN·m/m)": round(Mq, 3),
                    "M(kN·m/m)": round(M, 3),
                }
            )

    return pd.DataFrame(rows)


def calculate_moment_envelope(moment_case_df):
    rows = []
    for loc in MOMENT_LOCATIONS:
        display = MOMENT_LOCATION_INFO[loc]["display"]
        info = MOMENT_LOCATION_INFO[loc]
        df_loc = moment_case_df[moment_case_df["位置"] == display]
        max_row = df_loc.loc[df_loc["M(kN·m/m)"].idxmax()]
        min_row = df_loc.loc[df_loc["M(kN·m/m)"].idxmin()]
        rows.append(
            {
                "位置": display,
                "计算位置": info["position"],
                "最大弯矩Mmax(kN·m/m)": round(max_row["M(kN·m/m)"], 3),
                "Mmax控制工况": max_row["工况"],
                "最小弯矩Mmin(kN·m/m)": round(min_row["M(kN·m/m)"], 3),
                "Mmin控制工况": min_row["工况"],
            }
        )
    return pd.DataFrame(rows)


def calculate_shear_case_table(load_result, span_result):
    g = load_result["g"]
    q = load_result["q"]
    rows = []

    for case in LIVE_LOAD_CASES:
        for loc in SHEAR_LOCATIONS:
            ln = get_shear_span_for_location(loc, span_result)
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
                    "βg": beta_g,
                    "βq": beta_q,
                    "ln(m)": round(ln, 3),
                    "Vg(kN/m)": round(Vg, 3),
                    "Vq(kN/m)": round(Vq, 3),
                    "V(kN/m)": round(V, 3),
                }
            )

    return pd.DataFrame(rows)


def calculate_shear_envelope(shear_case_df):
    rows = []
    for loc in SHEAR_LOCATIONS:
        display = SHEAR_LOCATION_INFO[loc]["display"]
        info = SHEAR_LOCATION_INFO[loc]
        df_loc = shear_case_df[shear_case_df["位置"] == display]
        max_row = df_loc.loc[df_loc["V(kN/m)"].idxmax()]
        min_row = df_loc.loc[df_loc["V(kN/m)"].idxmin()]
        control_row = max_row if abs(max_row["V(kN/m)"]) >= abs(min_row["V(kN/m)"]) else min_row
        rows.append(
            {
                "位置": display,
                "计算位置": info["position"],
                "最大剪力Vmax(kN/m)": round(max_row["V(kN/m)"], 3),
                "Vmax控制工况": max_row["工况"],
                "最小剪力Vmin(kN/m)": round(min_row["V(kN/m)"], 3),
                "Vmin控制工况": min_row["工况"],
                "绝对值控制剪力(kN/m)": round(control_row["V(kN/m)"], 3),
                "控制工况": control_row["工况"],
            }
        )
    return pd.DataFrame(rows)


def get_adjacent_span_for_support_face(support_name, face_side, span_result):
    if support_name == "B":
        if face_side == "left":
            return span_result["edge_ln_m"], span_result["edge_l0_type"]
        return span_result["middle_ln_m"], span_result["middle_l0_type"]
    if support_name in ["C", "D"]:
        return span_result["middle_ln_m"], span_result["middle_l0_type"]
    if support_name == "E":
        if face_side == "left":
            return span_result["middle_ln_m"], span_result["middle_l0_type"]
        return span_result["edge_ln_m"], span_result["edge_l0_type"]
    return span_result["middle_ln_m"], span_result["middle_l0_type"]


def calculate_support_face_moment_case_table(moment_case_df, shear_case_df, span_result):
    """
    支座边缘弯矩修正。

    当 l0=lc：Mface = sign(Mc) × max(|Mc|-b/2×|V0|, 0)
    当 l0=1.1ln：Mface = sign(Mc) × max(|Mc|-0.05ln×|V0|, 0)

    Mc 与 V0 必须来自同一活荷载工况。
    """
    support_map = {
        "B": {"moment_position": "B", "left_shear": "VB左", "right_shear": "VB右"},
        "C": {"moment_position": "C", "left_shear": "VC左", "right_shear": "VC右"},
        "D": {"moment_position": "D", "left_shear": "VD左", "right_shear": "VD右"},
        "E": {"moment_position": "E", "left_shear": "VE左", "right_shear": "VE右"},
    }

    b_support = span_result["support_width_m"]
    rows = []

    for support_name, info in support_map.items():
        for case_name in moment_case_df["工况"].unique():
            m_row = moment_case_df[
                (moment_case_df["工况"] == case_name)
                & (moment_case_df["位置"] == info["moment_position"])
            ]
            if m_row.empty:
                continue
            Mc = float(m_row["M(kN·m/m)"].iloc[0])

            for face_side, shear_position, face_label in [
                ("left", info["left_shear"], "左边缘"),
                ("right", info["right_shear"], "右边缘"),
            ]:
                v_row = shear_case_df[
                    (shear_case_df["工况"] == case_name)
                    & (shear_case_df["位置"] == shear_position)
                ]
                if v_row.empty:
                    continue

                V0 = float(v_row["V(kN/m)"].iloc[0])
                ln_adjacent, l0_type = get_adjacent_span_for_support_face(
                    support_name, face_side, span_result
                )

                if l0_type == "1.1ln":
                    reduction = 0.05 * ln_adjacent * abs(V0)
                    rule = "l0=1.1ln，M=|Mc|-0.05ln|V0|"
                else:
                    reduction = b_support / 2 * abs(V0)
                    rule = "l0=lc，M=|Mc|-b/2|V0|"

                M_face_abs = max(abs(Mc) - reduction, 0.0)
                M_face = -M_face_abs if Mc < 0 else M_face_abs

                rows.append(
                    {
                        "工况": case_name,
                        "支座": support_name,
                        "边缘": face_label,
                        "位置": f"{support_name}{face_label}",
                        "Mc中心线弯矩(kN·m/m)": round(Mc, 3),
                        "V0(kN/m)": round(V0, 3),
                        "ln相邻净跨(m)": round(ln_adjacent, 3),
                        "跨度类型": l0_type,
                        "修正值(kN·m/m)": round(reduction, 3),
                        "支座边缘弯矩Mface(kN·m/m)": round(M_face, 3),
                        "修正规则": rule,
                    }
                )

    return pd.DataFrame(rows)


def calculate_support_face_moment_envelope(support_face_case_df):
    rows = []
    for position in support_face_case_df["位置"].unique():
        df = support_face_case_df[support_face_case_df["位置"] == position]
        max_row = df.loc[df["支座边缘弯矩Mface(kN·m/m)"].idxmax()]
        min_row = df.loc[df["支座边缘弯矩Mface(kN·m/m)"].idxmin()]
        rows.append(
            {
                "位置": position,
                "支座": min_row["支座"],
                "边缘": min_row["边缘"],
                "最大弯矩Mmax(kN·m/m)": round(max_row["支座边缘弯矩Mface(kN·m/m)"], 3),
                "Mmax控制工况": max_row["工况"],
                "最小弯矩Mmin(kN·m/m)": round(min_row["支座边缘弯矩Mface(kN·m/m)"], 3),
                "Mmin控制工况": min_row["工况"],
                "修正规则": min_row["修正规则"],
            }
        )
    return pd.DataFrame(rows)


# ============================================================
# 6. As 面积计算
# ============================================================

def calculate_effective_depth(assumed_bar_diameter_mm):
    project = get_project_data()
    h = project["slab_thickness_mm"]
    c = project["slab_cover_mm"]
    d = assumed_bar_diameter_mm
    return h - c - d / 2


def calculate_reinforcement_for_moment(M_kNm_per_m, h0_mm):
    """
    板正截面受弯配筋面积计算。

    按承载能力极限状态：
        αs = γd M / (fc b h0²)
        ξ = 1 - sqrt(1 - 2αs)
        As = ξ fc b h0 / fy

    说明：
    1. M_kNm_per_m 为弯矩包络或支座边缘弯矩，单位 kN·m/m；
    2. γd 为钢筋混凝土结构系数，取 1.2；
    3. b = 1000 mm，按 1m 宽板带计算；
    4. 只输出 As 面积，不输出具体配筋方式。
    """

    project = get_project_data()
    material = get_material_data()

    b = 1000.0
    h = project["slab_thickness_mm"]
    fc = material["fc_N_mm2"]
    fy = material["slab_rebar_fy_N_mm2"]

    gamma_d = 1.2

    M_Nmm = abs(M_kNm_per_m) * 1_000_000
    gamma_d_M_Nmm = gamma_d * M_Nmm

    if h0_mm <= 0:
        return None

    alpha_s = gamma_d_M_Nmm / (fc * b * h0_mm**2)

    if alpha_s >= 0.5:
        return {
            "gamma_d": gamma_d,
            "gamma_d_M_kNm": gamma_d * abs(M_kNm_per_m),
            "alpha_s": alpha_s,
            "xi": None,
            "As_calc": None,
            "As_min": None,
            "As_required": None,
            "status": "截面不足或超筋",
        }

    xi = 1 - math.sqrt(1 - 2 * alpha_s)

    As_calc = xi * fc * b * h0_mm / fy

    rho_min = get_slab_min_reinforcement_ratio()
    As_min = rho_min * b * h

    As_required = max(As_calc, As_min)

    status = "最小配筋率控制" if As_calc < As_min else "弯矩控制"

    return {
        "gamma_d": gamma_d,
        "gamma_d_M_kNm": gamma_d * abs(M_kNm_per_m),
        "alpha_s": alpha_s,
        "xi": xi,
        "As_calc": As_calc,
        "As_min": As_min,
        "As_required": As_required,
        "status": status,
    }



def calculate_plate_as_table(moment_envelope_df, support_face_envelope_df, assumed_bar_diameter_mm):
    """
    只计算 As 面积，不输出具体配筋方式。
    跨中采用跨中弯矩包络；支座采用支座边缘弯矩包络。
    """
    h0 = calculate_effective_depth(assumed_bar_diameter_mm)

    design_groups = [
        {
            "位置": "1/5",
            "计算截面": "边跨跨中",
            "内力来源": "跨中弯矩包络",
            "positions": ["1", "5"],
            "source": "mid_positive",
        },
        {
            "位置": "2/4",
            "计算截面": "第二、第四跨跨中",
            "内力来源": "跨中弯矩包络",
            "positions": ["2", "4"],
            "source": "mid_positive",
        },
        {
            "位置": "3",
            "计算截面": "第三跨跨中",
            "内力来源": "跨中弯矩包络",
            "positions": ["3"],
            "source": "mid_positive",
        },
        {
            "位置": "B/E",
            "计算截面": "B、E支座边缘",
            "内力来源": "支座边缘弯矩包络",
            "positions": ["B左边缘", "B右边缘", "E左边缘", "E右边缘"],
            "source": "support_negative",
        },
        {
            "位置": "C/D",
            "计算截面": "C、D支座边缘",
            "内力来源": "支座边缘弯矩包络",
            "positions": ["C左边缘", "C右边缘", "D左边缘", "D右边缘"],
            "source": "support_negative",
        },
    ]

    rows = []

    for group in design_groups:
        if group["source"] == "mid_positive":
            df = moment_envelope_df[moment_envelope_df["位置"].isin(group["positions"])]
            idx = df["最大弯矩Mmax(kN·m/m)"].idxmax()
            row = df.loc[idx]
            M = float(row["最大弯矩Mmax(kN·m/m)"])
            control_section = row["位置"]
        else:
            df = support_face_envelope_df[support_face_envelope_df["位置"].isin(group["positions"])]
            idx = df["最小弯矩Mmin(kN·m/m)"].idxmin()
            row = df.loc[idx]
            M = float(row["最小弯矩Mmin(kN·m/m)"])
            control_section = row["位置"]

        result = calculate_reinforcement_for_moment(M, h0)

        if result is None or result["As_required"] is None:
            rows.append(
                {
                    "位置": group["位置"],
                    "计算截面": group["计算截面"],
                    "控制截面": control_section,
                    "内力来源": group["内力来源"],
                    "M(kN·m/m)": round(abs(M), 3),
                    "γd": result["gamma_d"],
                    "γdM(kN·m/m)": round(result["gamma_d_M_kNm"], 3),
                    "αs": round(result["alpha_s"], 4),
                    "ξ": "-",
                    "As计算(mm²/m)": "-",
                    "As,min(mm²/m)": "-",
                    "As采用(mm²/m)": "-",
                    "控制情况": "无法计算",
                }
            )
            continue

        rows.append(
            {
                "位置": group["位置"],
                "计算截面": group["计算截面"],
                "控制截面": control_section,
                "内力来源": group["内力来源"],
                "M(kN·m/m)": round(abs(M), 3),
                "γd": result["gamma_d"],
                "γdM(kN·m/m)": round(result["gamma_d_M_kNm"], 3),
                "αs": round(result["alpha_s"], 4),
                "ξ": round(result["xi"], 4),
                "As计算(mm²/m)": round(result["As_calc"], 1),
                "As,min(mm²/m)": round(result["As_min"], 1),
                "As采用(mm²/m)": round(result["As_required"], 1),
                "控制情况": result["status"],
            }
        )

    return pd.DataFrame(rows), h0


# ============================================================
# 7. 图形：计算简图、弯矩包络图、剪力包络图
# ============================================================

def draw_plate_calculation_diagram(span_result, load_result):
    moment_spans = span_result["moment_spans"]
    xs = make_positions(moment_spans)

    fig, ax = plt.subplots(figsize=(11, 2.8))
    ax.plot([xs[0], xs[-1]], [0, 0], color="black", linewidth=2)

    for i, x in enumerate(xs):
        ax.plot([x], [0], marker="^", markersize=9, color="black")
        ax.text(x, -0.25, chr(ord("A") + i), ha="center", va="top", fontsize=10)

    for i in range(24):
        x = xs[0] + (xs[-1] - xs[0]) * (i + 0.5) / 24
        ax.arrow(x, 0.95, 0, -0.55, head_width=0.05, head_length=0.08,
                 length_includes_head=True, color="black")

    ax.text((xs[0] + xs[-1]) / 2, 1.12,
            f"g={load_result['g']:.3f} kN/m，q={load_result['q']:.3f} kN/m",
            ha="center", fontsize=10)

    for i, span in enumerate(moment_spans):
        mid = (xs[i] + xs[i + 1]) / 2
        ax.plot([xs[i], xs[i + 1]], [-0.42, -0.42], color="black", linewidth=0.8)
        ax.text(mid, -0.55, f"l0={span:.3f}m", ha="center", fontsize=9)

    ax.text((xs[0] + xs[-1]) / 2, -0.9,
            "五跨连续单向板，取1m宽板带计算；图中跨度为弯矩计算跨度l0",
            ha="center", fontsize=10)

    ax.set_xlim(xs[0] - 0.5, xs[-1] + 0.5)
    ax.set_ylim(-1.1, 1.4)
    ax.axis("off")
    return fig


def _get_case_moment(moment_case_df, case_name, position):
    df = moment_case_df[(moment_case_df["工况"] == case_name) & (moment_case_df["位置"] == position)]
    if df.empty:
        return 0.0
    return float(df["M(kN·m/m)"].iloc[0])


def _get_case_shear(shear_case_df, case_name, position):
    df = shear_case_df[(shear_case_df["工况"] == case_name) & (shear_case_df["位置"] == position)]
    if df.empty:
        return 0.0
    return float(df["V(kN/m)"].iloc[0])


def draw_moment_envelope(moment_case_df, moment_envelope_df, support_face_envelope_df, span_result):
    """
    动态弯矩包络图。
    横坐标采用弯矩计算跨度 l0，所以边跨不会显示为 lc=1.940m，而显示为程序计算得到的 l0。
    正弯矩按教材习惯画在下方，负弯矩画在上方。
    """
    moment_spans = span_result["moment_spans"]
    xs = make_positions(moment_spans)
    case_names = list(moment_case_df["工况"].unique())

    support_positions = ["A", "B", "C", "D", "E", "F"]
    span_mid_positions = ["1", "2", "3", "4", "5"]

    support_moment_pos = [None, "B", "C", "D", "E", None]

    fig, ax = plt.subplots(figsize=(12, 5.5))
    ax.axhline(0, color="black", linewidth=1.2)

    all_y = [0.0]
    first_max = True
    first_min = True

    for i in range(5):
        x0 = xs[i]
        x2 = xs[i + 1]
        xm = (x0 + x2) / 2
        x_grid = np.linspace(x0, x2, 100)
        curves = []

        for case_name in case_names:
            left_support = support_moment_pos[i]
            right_support = support_moment_pos[i + 1]
            m0 = 0.0 if left_support is None else _get_case_moment(moment_case_df, case_name, left_support)
            mm = _get_case_moment(moment_case_df, case_name, span_mid_positions[i])
            m2 = 0.0 if right_support is None else _get_case_moment(moment_case_df, case_name, right_support)

            x_points = np.array([x0, xm, x2])
            m_points = np.array([m0, mm, m2])
            try:
                coef = np.polyfit(x_points, m_points, 2)
                m_grid = coef[0] * x_grid**2 + coef[1] * x_grid + coef[2]
            except Exception:
                m_grid = np.interp(x_grid, x_points, m_points)
            curves.append(m_grid)

        if not curves:
            continue

        curves = np.vstack(curves)
        m_max = np.max(curves, axis=0)
        m_min = np.min(curves, axis=0)

        # 图示方向：M为正画向下，所以 y=-M。
        y_max = -m_max
        y_min = -m_min
        all_y.extend(y_max.tolist())
        all_y.extend(y_min.tolist())

        ax.plot(x_grid, y_max, color="black", linewidth=1.8,
                label="最大正弯矩包络" if first_max else None)
        ax.plot(x_grid, y_min, color="black", linewidth=1.8,
                label="最小负弯矩包络" if first_min else None)
        first_max = False
        first_min = False

        # 跨中控制值标注
        df_mid = moment_envelope_df[moment_envelope_df["位置"] == span_mid_positions[i]]
        if not df_mid.empty:
            mpos = float(df_mid["最大弯矩Mmax(kN·m/m)"].iloc[0])
            mneg = float(df_mid["最小弯矩Mmin(kN·m/m)"].iloc[0])
            if abs(mpos) > 1e-6:
                ax.plot(xm, -mpos, marker="o", color="black")
                ax.text(xm, -mpos, f"{span_mid_positions[i]}\n{mpos:.2f}",
                        ha="center", va="top", fontsize=8)
            if mneg < -1e-6:
                ax.plot(xm, -mneg, marker="o", color="black")
                ax.text(xm, -mneg, f"{abs(mneg):.2f}",
                        ha="center", va="bottom", fontsize=8)

    # 支座中心线负弯矩峰值与支座边缘修正值标注
    support_face_names = {
        "B": ("B左边缘", "B右边缘"),
        "C": ("C左边缘", "C右边缘"),
        "D": ("D左边缘", "D右边缘"),
        "E": ("E左边缘", "E右边缘"),
    }
    support_index = {"B": 1, "C": 2, "D": 3, "E": 4}

    for support_name, (left_face, right_face) in support_face_names.items():
        x_center = xs[support_index[support_name]]
        df_center = moment_envelope_df[moment_envelope_df["位置"] == support_name]
        if df_center.empty:
            continue
        mc_min = float(df_center["最小弯矩Mmin(kN·m/m)"].iloc[0])
        y_center = -mc_min
        all_y.append(y_center)

        ax.plot([x_center, x_center], [0, y_center], color="black", linewidth=0.9)
        ax.plot(x_center, y_center, marker="^", color="black")
        ax.text(x_center, y_center, f"{support_name}\n{abs(mc_min):.2f}",
                ha="center", va="bottom", fontsize=9)

        # 支座边缘值只标点，不用错误地连成固定图。
        for side, face_name in [("left", left_face), ("right", right_face)]:
            df_face = support_face_envelope_df[support_face_envelope_df["位置"] == face_name]
            if df_face.empty:
                continue
            m_face = float(df_face["最小弯矩Mmin(kN·m/m)"].iloc[0])

            # 根据支座边缘修正规则确定在图上的局部偏移。
            # l0=lc 时取 b/2；l0=1.1ln 时按 0.05ln 的修正距离表示。
            rule_text = str(df_face["修正规则"].iloc[0])
            if "0.05ln" in rule_text:
                if support_name == "B" and side == "left":
                    offset = 0.05 * span_result["edge_ln_m"]
                elif support_name == "E" and side == "right":
                    offset = 0.05 * span_result["edge_ln_m"]
                else:
                    offset = 0.05 * span_result["middle_ln_m"]
            else:
                offset = span_result["support_width_m"] / 2

            x_face = x_center - offset if side == "left" else x_center + offset
            y_face = -m_face
            all_y.append(y_face)
            ax.plot(x_face, y_face, marker="s", color="black")
            ax.text(x_face, y_face, f"{abs(m_face):.2f}",
                    ha="right" if side == "left" else "left", va="bottom", fontsize=8)

    # 轴线与尺寸标注
    for i, x in enumerate(xs):
        ax.axvline(x, color="gray", linewidth=0.6, linestyle="--")
        ax.text(x, 0, support_positions[i], ha="center", va="bottom", fontsize=10)

    min_y = min(all_y)
    max_y = max(all_y)
    height = max_y - min_y if max_y > min_y else 1.0
    dim_y = min_y - 0.16 * height

    for i, span in enumerate(moment_spans):
        ax.plot([xs[i], xs[i + 1]], [dim_y, dim_y], color="black", linewidth=0.8)
        ax.plot([xs[i], xs[i]], [dim_y - 0.03 * height, dim_y + 0.03 * height], color="black", linewidth=0.8)
        ax.plot([xs[i + 1], xs[i + 1]], [dim_y - 0.03 * height, dim_y + 0.03 * height], color="black", linewidth=0.8)
        ax.text((xs[i] + xs[i + 1]) / 2, dim_y - 0.04 * height,
                f"l0={span:.3f}m", ha="center", va="top", fontsize=8)

    ax.set_xlim(xs[0] - 0.35, xs[-1] + 0.35)
    ax.set_ylim(dim_y - 0.18 * height, max_y + 0.18 * height)
    ax.set_title("板弯矩包络图")
    ax.set_xlabel("弯矩图横坐标采用各跨弯矩计算跨度 l0")
    ax.set_ylabel("图示方向：正弯矩向下，负弯矩向上")
    ax.grid(True, linestyle="--", alpha=0.30)
    ax.legend(loc="best")
    return fig


def draw_shear_envelope(shear_case_df, shear_envelope_df, span_result):
    """
    动态剪力包络图。

    修正原则：
    1. 剪力图横坐标采用净跨 ln，与弯矩图采用 l0 不同；
    2. 每一跨单独按该跨左、右端剪力作线性变化；
    3. 支座两侧剪力不是同一个截面值，必须分成 B左/B右、C左/C右等；
    4. 内支座处画竖向跳变线，避免把相邻两跨的剪力斜线错误连成一条连续线；
    5. 最大包络和最小包络分别由各工况在同一横坐标处取 max/min 得到；
    6. 图形由 shear_case_df 与 span_result 动态生成，不使用固定图。
    """

    shear_spans = span_result["shear_spans"]
    xs = make_positions(shear_spans)
    case_names = list(shear_case_df["工况"].unique())

    # 每一跨的左、右剪力截面名称。
    # 这些截面必须成对使用，不能把 VB左 与 VB右 当成同一个值。
    span_shear_positions = [
        ("VA", "VB左"),
        ("VB右", "VC左"),
        ("VC右", "VD左"),
        ("VD右", "VE左"),
        ("VE右", "VF"),
    ]

    fig, ax = plt.subplots(figsize=(12.5, 5.0))
    ax.axhline(0, color="black", linewidth=1.2)

    all_y = [0.0]
    first_max = True
    first_min = True

    # 为了显示支座左右侧剪力差，在内支座附近给左右侧一个极小水平偏移。
    total_length = xs[-1] - xs[0]
    side_gap = max(total_length * 0.006, 0.015)

    # 保存各支座左右侧包络值，用于画竖向跳变和标注。
    side_values = {}

    for i, (left_pos, right_pos) in enumerate(span_shear_positions):
        span_left = xs[i]
        span_right = xs[i + 1]

        # 内支座附近剪力左、右截面分开显示；端支座不偏移。
        plot_left = span_left + (side_gap if i > 0 else 0.0)
        plot_right = span_right - (side_gap if i < len(span_shear_positions) - 1 else 0.0)

        x_grid = np.linspace(plot_left, plot_right, 80)
        curves = []

        for case_name in case_names:
            v_left = _get_case_shear(shear_case_df, case_name, left_pos)
            v_right = _get_case_shear(shear_case_df, case_name, right_pos)
            v_grid = np.interp(x_grid, [plot_left, plot_right], [v_left, v_right])
            curves.append(v_grid)

        if not curves:
            continue

        curves = np.vstack(curves)
        v_max = np.max(curves, axis=0)
        v_min = np.min(curves, axis=0)

        all_y.extend(v_max.tolist())
        all_y.extend(v_min.tolist())

        ax.plot(
            x_grid,
            v_max,
            color="black",
            linewidth=2.0,
            linestyle="-",
            label="最大剪力包络" if first_max else None,
        )
        ax.plot(
            x_grid,
            v_min,
            color="black",
            linewidth=2.0,
            linestyle="--",
            label="最小剪力包络" if first_min else None,
        )
        first_max = False
        first_min = False

        # 记录本跨左右端的包络端值，后面用于支座跳变。
        side_values[left_pos] = {
            "x": plot_left,
            "vmax": float(v_max[0]),
            "vmin": float(v_min[0]),
        }
        side_values[right_pos] = {
            "x": plot_right,
            "vmax": float(v_max[-1]),
            "vmin": float(v_min[-1]),
        }

    # --------------------------------------------------------
    # 内支座竖向跳变
    # --------------------------------------------------------
    support_jump_pairs = [
        ("B", "VB左", "VB右", xs[1]),
        ("C", "VC左", "VC右", xs[2]),
        ("D", "VD左", "VD右", xs[3]),
        ("E", "VE左", "VE右", xs[4]),
    ]

    for support_label, left_pos, right_pos, x_support in support_jump_pairs:
        if left_pos not in side_values or right_pos not in side_values:
            continue

        left_vmax = side_values[left_pos]["vmax"]
        right_vmax = side_values[right_pos]["vmax"]
        left_vmin = side_values[left_pos]["vmin"]
        right_vmin = side_values[right_pos]["vmin"]

        all_y.extend([left_vmax, right_vmax, left_vmin, right_vmin])

        # 最大包络竖向跳变
        ax.plot(
            [x_support, x_support],
            [left_vmax, right_vmax],
            color="black",
            linewidth=1.4,
            linestyle="-",
        )

        # 最小包络竖向跳变
        ax.plot(
            [x_support, x_support],
            [left_vmin, right_vmin],
            color="black",
            linewidth=1.4,
            linestyle="--",
        )

    # --------------------------------------------------------
    # 标注关键截面包络值
    # --------------------------------------------------------
    # 先建立包络表查询，标注使用表中的精确包络值，位置使用左右偏移。
    envelope_lookup = {}
    for _, row in shear_envelope_df.iterrows():
        envelope_lookup[row["位置"]] = {
            "vmax": float(row["最大剪力Vmax(kN/m)"]),
            "vmin": float(row["最小剪力Vmin(kN/m)"]),
        }

    label_positions = {
        "VA": xs[0],
        "VB左": xs[1] - side_gap,
        "VB右": xs[1] + side_gap,
        "VC左": xs[2] - side_gap,
        "VC右": xs[2] + side_gap,
        "VD左": xs[3] - side_gap,
        "VD右": xs[3] + side_gap,
        "VE左": xs[4] - side_gap,
        "VE右": xs[4] + side_gap,
        "VF": xs[5],
    }

    for pos, x in label_positions.items():
        if pos not in envelope_lookup:
            continue

        vmax = envelope_lookup[pos]["vmax"]
        vmin = envelope_lookup[pos]["vmin"]

        ax.plot(x, vmax, marker="o", color="black", markersize=4)
        ax.plot(x, vmin, marker="o", color="black", markersize=4)

        # 内支座左右侧文字错开，避免重叠。
        ha = "center"
        if "左" in pos:
            ha = "right"
        elif "右" in pos:
            ha = "left"

        ax.text(
            x,
            vmax,
            f"{pos}\n{vmax:.2f}",
            ha=ha,
            va="bottom",
            fontsize=7,
        )
        ax.text(
            x,
            vmin,
            f"{vmin:.2f}",
            ha=ha,
            va="top",
            fontsize=7,
        )

    # --------------------------------------------------------
    # 支座线、支座字母与净跨尺寸
    # --------------------------------------------------------
    support_labels = ["A", "B", "C", "D", "E", "F"]
    for i, x in enumerate(xs):
        ax.axvline(x, color="gray", linewidth=0.6, linestyle="--")
        ax.text(x, 0, support_labels[i], ha="center", va="bottom", fontsize=10)

    min_y = min(all_y)
    max_y = max(all_y)
    height = max_y - min_y if max_y > min_y else 1.0
    dim_y = min_y - 0.18 * height

    for i, span in enumerate(shear_spans):
        x1 = xs[i]
        x2 = xs[i + 1]
        ax.plot([x1, x2], [dim_y, dim_y], color="black", linewidth=0.8)
        ax.plot([x1, x1], [dim_y - 0.03 * height, dim_y + 0.03 * height], color="black", linewidth=0.8)
        ax.plot([x2, x2], [dim_y - 0.03 * height, dim_y + 0.03 * height], color="black", linewidth=0.8)
        ax.text(
            (x1 + x2) / 2,
            dim_y - 0.05 * height,
            f"ln={span:.3f}m",
            ha="center",
            va="top",
            fontsize=8,
        )

    ax.set_xlim(xs[0] - 0.35, xs[-1] + 0.35)
    ax.set_ylim(dim_y - 0.20 * height, max_y + 0.18 * height)
    ax.set_title("板剪力包络图")
    ax.set_xlabel("剪力图横坐标采用各跨净跨 ln；内支座左右侧剪力分开显示")
    ax.set_ylabel("V / kN/m")
    ax.grid(True, linestyle="--", alpha=0.30)
    ax.legend(loc="best")
    return fig

# ============================================================
# 8. 计算书说明
# ============================================================

def build_plate_note(load_result, span_result, moment_envelope_df, support_face_envelope_df, shear_envelope_df, as_df, h0):
    max_positive = moment_envelope_df["最大弯矩Mmax(kN·m/m)"].max()
    min_support_face = support_face_envelope_df["最小弯矩Mmin(kN·m/m)"].min()
    max_shear_abs = shear_envelope_df["绝对值控制剪力(kN/m)"].abs().max()

    note = (
        "板按弹性连续板内力系数法计算，取1m宽板带作为计算单元。"
        "弯矩计算跨度按弹性方法确定：一般取支座中心线间距离lc；"
        "当支座宽度较大时，板按b>0.1lc判断，取l0=1.1ln。"
        f"本题边跨l0={span_result['edge_l0_m']:.3f}m，中跨l0={span_result['middle_l0_m']:.3f}m；"
        f"边跨净跨ln={span_result['edge_ln_m']:.3f}m，中跨净跨ln={span_result['middle_ln_m']:.3f}m。"
        "弯矩按M=αg·g·l0²+αq·q·l0²计算，剪力按V=βg·g·ln+βq·q·ln计算。"
        "支座负弯矩先由系数表得到支座中心线弯矩Mc，再按同一工况的支座剪力V0修正到支座边缘；"
        "当l0=lc时，Mface=|Mc|-b/2|V0|；当l0=1.1ln时，Mface=|Mc|-0.05ln|V0|。"
        f"恒荷载标准值gk={load_result['gk']:.3f}kN/m²，活荷载标准值qk={load_result['qk']:.3f}kN/m²；"
        f"{load_result['load_level_note']}，{load_result['equivalent_note']}。"
        f"跨中最大正弯矩包络值为{max_positive:.3f}kN·m/m，"
        f"支座边缘最小负弯矩包络值为{min_support_face:.3f}kN·m/m，"
        f"剪力包络中最大绝对剪力为{max_shear_abs:.3f}kN/m。"
        f"板有效高度h0={h0:.1f}mm。"
        "正截面配筋面积按αs=M/(fc·b·h0²)，ξ=1-sqrt(1-2αs)，As=ξfc·b·h0/fy计算，"
        "并与最小配筋面积As,min=ρmin·b·h比较，取较大值作为As采用值。本模块只输出As面积，不输出具体配筋方式。"
    )
    return note


# ============================================================
# 9. 页面渲染
# ============================================================

def render_plate_page():
    project = get_project_data()
    st.caption(f"当前组号：{project['group_name']}")

    if "layout_scheme" not in st.session_state:
        st.warning("尚未应用结构布置方案。板计算将暂按默认板跨2.0m进行。")

    if "section_confirmed" not in st.session_state:
        st.warning("尚未应用截面初估结果。板计算仍可运行，但建议先完成截面初估。")

    st.markdown("#### 计算控制参数")

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        live_load_type = st.selectbox("活荷载分项系数类型", ["一般可变荷载 γQ1", "可控制可变荷载 γQ2"], index=0)
    with col2:
        load_level_text = st.selectbox("内力计算荷载水平", ["设计值", "标准值"], index=0)
    with col3:
        use_equivalent_load = st.checkbox("采用板折算荷载", value=True)
    with col4:
        assumed_bar_diameter_mm = st.number_input("估算受力筋直径d / mm", value=8, min_value=6, max_value=20, step=1)

    st.info("当前模块只计算As面积；不输出具体配筋方式、分离式配筋、负筋伸入长度或构造配筋。")

    load_result = calculate_plate_load(
        use_general_live_load=(live_load_type == "一般可变荷载 γQ1"),
        use_equivalent_load=use_equivalent_load,
        load_level="design" if load_level_text == "设计值" else "standard",
    )

    span_result = calculate_plate_spans()

    st.divider()

    st.markdown("#### 1. 板计算简图")
    st.pyplot(draw_plate_calculation_diagram(span_result, load_result))

    st.markdown("#### 2. 板荷载计算")
    st.dataframe(load_result["table"], use_container_width=True, hide_index=True)

    st.markdown("#### 3. 弹性方法计算跨度")
    st.info(span_result["source"])
    st.dataframe(span_result["table"], use_container_width=True, hide_index=True)

    st.markdown("#### 4. 活荷载工况弯矩计算")
    moment_case_df = calculate_moment_case_table(load_result, span_result)
    st.dataframe(moment_case_df, use_container_width=True, hide_index=True)

    st.markdown("#### 5. 支座中心线弯矩包络")
    moment_envelope_df = calculate_moment_envelope(moment_case_df)
    st.dataframe(moment_envelope_df, use_container_width=True, hide_index=True)

    st.markdown("#### 6. 活荷载工况剪力计算")
    shear_case_df = calculate_shear_case_table(load_result, span_result)
    st.dataframe(shear_case_df, use_container_width=True, hide_index=True)

    st.markdown("#### 7. 剪力包络")
    shear_envelope_df = calculate_shear_envelope(shear_case_df)
    st.dataframe(shear_envelope_df, use_container_width=True, hide_index=True)

    st.markdown("#### 8. 支座边缘弯矩计算")
    support_face_case_df = calculate_support_face_moment_case_table(moment_case_df, shear_case_df, span_result)
    st.dataframe(support_face_case_df, use_container_width=True, hide_index=True)

    st.markdown("#### 9. 支座边缘弯矩包络")
    support_face_envelope_df = calculate_support_face_moment_envelope(support_face_case_df)
    st.dataframe(support_face_envelope_df, use_container_width=True, hide_index=True)

    st.markdown("#### 10. 弯矩包络图")
    st.pyplot(draw_moment_envelope(moment_case_df, moment_envelope_df, support_face_envelope_df, span_result))

    st.markdown("#### 11. 剪力包络图")
    st.pyplot(draw_shear_envelope(shear_case_df, shear_envelope_df, span_result))

    st.markdown("#### 12. 正截面As面积计算")
    as_df, h0 = calculate_plate_as_table(moment_envelope_df, support_face_envelope_df, assumed_bar_diameter_mm)
    st.dataframe(as_df, use_container_width=True, hide_index=True)

    st.markdown("#### 13. 计算书说明")
    note = build_plate_note(load_result, span_result, moment_envelope_df, support_face_envelope_df, shear_envelope_df, as_df, h0)
    st.text_area("可复制到计算书", value=note, height=190)

    if st.button("保存板计算结果", type="primary"):
        st.session_state["plate_load_result"] = load_result
        st.session_state["plate_span_result"] = span_result
        st.session_state["plate_moment_case_table"] = moment_case_df
        st.session_state["plate_moment_envelope_table"] = moment_envelope_df
        st.session_state["plate_shear_case_table"] = shear_case_df
        st.session_state["plate_shear_envelope_table"] = shear_envelope_df
        st.session_state["plate_support_face_case_table"] = support_face_case_df
        st.session_state["plate_support_face_envelope_table"] = support_face_envelope_df
        st.session_state["plate_as_table"] = as_df
        st.session_state["plate_calculation_note"] = note
        st.session_state["plate_calculation_confirmed"] = True
        st.success("板计算结果已保存。")
