# data_defaults.py
# 存放课程设计默认参数和规范参数
# 本文件只负责“数据”，不负责页面显示，也不负责复杂计算

DEFAULT_PROJECT = {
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

    "slab_bearing_length_mm": 120,
    "beam_bearing_length_mm": 240,

    "slab_cover_mm": 20,
    "beam_cover_mm": 30,
}

DEFAULT_LOAD = {
    "rc_unit_weight_kN_m3": 25.0,
    "terrazzo_load_kN_m2": 0.65,
    "plaster_unit_weight_kN_m3": 17.0,
    "plaster_thickness_m": 0.015,
    "live_load_kN_m2": 4.0,
}

DEFAULT_MATERIAL = {
    "concrete_grade": "C20",
    "fc_N_mm2": 9.6,
    "ft_N_mm2": 1.10,

    "slab_rebar_grade": "HPB300",
    "slab_rebar_fy_N_mm2": 270,

    "beam_main_rebar_grade": "HRB335",
    "beam_main_rebar_fy_N_mm2": 300,

    "stirrup_grade": "HPB300",
    "stirrup_fyv_N_mm2": 270,
}

DEFAULT_FACTORS = {
    "gamma0": 1.0,
    "gammaG_unfavorable": 1.05,
    "gammaG_favorable": 0.95,
    "gammaQ_general": 1.20,
    "gammaQ_controlled": 1.10,
}

MIN_REINFORCEMENT_RATIO = {
    "HPB300_slab": 0.0025,
    "HPB300_beam": 0.0020,
    "HRB335_slab": 0.0020,
    "HRB335_beam": 0.0015,
}

MIN_STIRRUP_RATIO = {
    "HPB300": 0.0012,
    "HRB335": 0.0010,
}

ANCHORAGE_LENGTH = {
    "HPB300_C20": "35d",
    "HRB335_C20": "40d",
}