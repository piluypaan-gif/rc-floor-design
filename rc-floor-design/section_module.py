# section_module.py
# 截面尺寸初估页面
# 功能：根据用户输入的截面尺寸进行初步校核

import pandas as pd
import streamlit as st

from state_manager import get_project_data


def judge_range(value, lower=None, upper=None):
    """
    判断 value 是否在推荐范围内。
    """

    if lower is not None and value < lower:
        return "不通过", "小于限值"

    if upper is not None and value > upper:
        return "不通过", "大于限值"

    return "通过", "满足推荐范围"


def build_section_check_table():
    """
    生成截面尺寸初估校核表。
    """

    project = get_project_data()

    main_b = project["main_beam_b_mm"]
    main_h = project["main_beam_h_mm"]

    secondary_b = project["secondary_beam_b_mm"]
    secondary_h = project["secondary_beam_h_mm"]

    slab_h = project["slab_thickness_mm"]

    layout_scheme = st.session_state.get("layout_scheme", None)

    if layout_scheme is None:
        slab_span_m = project.get("slab_span_m", 2.0)
        secondary_span_m = project.get("secondary_beam_span_m", 6.0)
        main_span_m = project.get("main_beam_span_m", 6.0)
    else:
        slab_span_m = layout_scheme["板跨/次梁间距(m)"]
        secondary_span_m = layout_scheme["次梁跨度(m)"]
        main_span_m = layout_scheme["主梁跨度(m)"]

    slab_span_mm = slab_span_m * 1000
    secondary_span_mm = secondary_span_m * 1000
    main_span_mm = main_span_m * 1000

    slab_h_min = max(slab_span_mm / 40, 80)

    secondary_h_min = secondary_span_mm / 18
    secondary_h_max = secondary_span_mm / 12

    secondary_b_min = secondary_h / 3
    secondary_b_max = secondary_h / 2

    main_h_min = main_span_mm / 15
    main_h_max = main_span_mm / 10

    main_b_min = main_h / 3
    main_b_max = main_h / 2

    rows = []

    status, note = judge_range(main_b, main_b_min, main_b_max)
    rows.append(
        {
            "校核项": "主梁宽",
            "状态": status,
            "当前值": round(main_b, 3),
            "限值": f"{main_b_min:.1f}~{main_b_max:.1f}",
            "单位": "mm",
            "说明": note,
        }
    )

    status, note = judge_range(main_h, main_h_min, main_h_max)
    rows.append(
        {
            "校核项": "主梁高",
            "状态": status,
            "当前值": round(main_h, 3),
            "限值": f"{main_h_min:.1f}~{main_h_max:.1f}",
            "单位": "mm",
            "说明": note,
        }
    )

    status, note = judge_range(slab_h, slab_h_min, None)
    rows.append(
        {
            "校核项": "板厚",
            "状态": status,
            "当前值": round(slab_h, 3),
            "限值": f"≥{slab_h_min:.1f}",
            "单位": "mm",
            "说明": "满足最小厚度要求" if status == "通过" else note,
        }
    )

    status, note = judge_range(secondary_b, secondary_b_min, secondary_b_max)
    rows.append(
        {
            "校核项": "次梁宽",
            "状态": status,
            "当前值": round(secondary_b, 3),
            "限值": f"{secondary_b_min:.1f}~{secondary_b_max:.1f}",
            "单位": "mm",
            "说明": note,
        }
    )

    status, note = judge_range(secondary_h, secondary_h_min, secondary_h_max)
    rows.append(
        {
            "校核项": "次梁高",
            "状态": status,
            "当前值": round(secondary_h, 3),
            "限值": f"{secondary_h_min:.1f}~{secondary_h_max:.1f}",
            "单位": "mm",
            "说明": note,
        }
    )

    return pd.DataFrame(rows)


def count_status(df):
    """
    统计状态数量。
    """

    pass_count = int((df["状态"] == "通过").sum())
    warning_count = int((df["状态"] == "警告").sum())
    fail_count = int((df["状态"] == "不通过").sum())
    student_confirm_count = int((df["状态"] == "学生确认").sum())

    return pass_count, warning_count, fail_count, student_confirm_count


def render_section_page():
    """
    Streamlit 页面：截面尺寸初估。
    """

    project = get_project_data()

    st.caption(f"当前组号：{project['group_name']}")

    if "layout_scheme" not in st.session_state:
        st.warning("尚未应用结构布置方案。当前按基本参数中的默认跨度进行截面初估。")

    df = build_section_check_table()

    pass_count, warning_count, fail_count, student_confirm_count = count_status(df)

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("通过", pass_count)

    with col2:
        st.metric("警告", warning_count)

    with col3:
        st.metric("不通过", fail_count)

    with col4:
        st.metric("学生确认", student_confirm_count)

    st.dataframe(df, use_container_width=True, hide_index=True)

    if fail_count == 0:
        st.success("截面尺寸初估结果：当前参数均通过初步校核。")
    else:
        st.error("截面尺寸初估结果：存在不通过项目，需要调整截面尺寸。")

    if st.button("应用截面尺寸到后续计算", type="primary"):
        st.session_state["section_check_table"] = df
        st.session_state["section_confirmed"] = True
        st.success("截面尺寸已应用到后续计算。")