# layout_module.py
# 结构布置方案页面
# 功能：根据用户输入的 L1、L2 自动生成候选方案，并保存学生采用方案

import pandas as pd
import streamlit as st

from state_manager import get_project_data


def build_candidate_schemes():
    """
    根据用户输入的 L1、L2 生成候选结构布置方案。

    目前采用课程设计常用候选：
    主梁跨数：3、4、5
    次梁跨数：5、6
    每个主梁跨内分为 3 个板跨
    """

    project = get_project_data()

    L1 = project["L1_m"]
    L2 = project["L2_m"]

    slab_divisions = project.get("slab_divisions_per_main_span", 3)

    scheme_settings = [
        ("A", 3, 5),
        ("B", 3, 6),
        ("C", 4, 5),
        ("D", 4, 6),
        ("E", 5, 5),
        ("F", 5, 6),
    ]

    data = []

    for name, main_span_count, secondary_span_count in scheme_settings:
        main_span = L1 / main_span_count
        secondary_span = L2 / secondary_span_count
        slab_span = main_span / slab_divisions
        slab_actual_span_count = main_span_count * slab_divisions

        ratio = secondary_span / slab_span if slab_span > 0 else 0

        if ratio >= 3:
            slab_judgement = "满足单向板条件"
        elif ratio >= 2:
            slab_judgement = "临界，需学生确认"
        else:
            slab_judgement = "不建议按单向板"

        data.append(
            {
                "方案": name,
                "L1(m)": round(L1, 3),
                "L2(m)": round(L2, 3),
                "主梁跨数": main_span_count,
                "主梁跨度(m)": round(main_span, 3),
                "次梁跨数": secondary_span_count,
                "次梁跨度(m)": round(secondary_span, 3),
                "每主梁内板跨数": slab_divisions,
                "板跨/次梁间距(m)": round(slab_span, 3),
                "板实际跨数": slab_actual_span_count,
                "板长短边比": round(ratio, 3),
                "单向板判断": slab_judgement,
                "计算简化模型": (
                    f"五跨连续板；五跨连续次梁；{main_span_count}跨连续主梁"
                ),
            }
        )

    return pd.DataFrame(data)


def build_reason(selected_scheme):
    """
    根据学生选择的方案生成简短选择理由。
    """

    scheme = selected_scheme["方案"]
    L1 = selected_scheme["L1(m)"]
    L2 = selected_scheme["L2(m)"]
    main_span = selected_scheme["主梁跨度(m)"]
    secondary_span = selected_scheme["次梁跨度(m)"]
    slab_span = selected_scheme["板跨/次梁间距(m)"]
    ratio = selected_scheme["板长短边比"]
    model = selected_scheme["计算简化模型"]

    reason = (
        f"采用方案 {scheme}：楼盖平面尺寸 L1={L1:g}m、L2={L2:g}m，"
        f"主梁跨度为 {main_span:g}m，次梁跨度为 {secondary_span:g}m，"
        f"板跨即次梁间距为 {slab_span:g}m。"
        f"板长短边比为 {ratio:g}，可用于判断单向板条件。"
        f"该方案形成板—次梁—主梁的传力体系，计算模型采用：{model}。"
    )

    return reason


def render_layout_page():
    """
    Streamlit 页面：结构布置方案。
    """

    project = get_project_data()

    st.caption(f"当前组号：{project['group_name']}")

    st.markdown("#### 设计尺寸")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("L1 (m)", f"{project['L1_m']:.1f}")

    with col2:
        st.metric("L2 (m)", f"{project['L2_m']:.1f}")

    with col3:
        st.metric(
            "每主梁内板跨数",
            project.get("slab_divisions_per_main_span", 3),
        )

    st.markdown("#### 候选方案")

    df = build_candidate_schemes()

    st.dataframe(df, use_container_width=True, hide_index=True)

    st.markdown("#### 学生采用方案")

    scheme_options = df["方案"].tolist()

    default_index = scheme_options.index("C") if "C" in scheme_options else 0

    selected_name = st.selectbox(
        "采用方案",
        scheme_options,
        index=default_index,
    )

    selected_row = df[df["方案"] == selected_name].iloc[0].to_dict()

    reason = build_reason(selected_row)

    st.markdown("#### 选择理由")

    edited_reason = st.text_area(
        "可修改说明",
        value=reason,
        height=120,
    )

    if st.button("应用到后续计算参数", type="primary"):
        st.session_state["layout_scheme"] = selected_row
        st.session_state["layout_reason"] = edited_reason
        st.success(f"已采用方案 {selected_name}，并传递给后续计算。")

    if "layout_scheme" in st.session_state:
        st.info(f"当前已应用方案：{st.session_state['layout_scheme']['方案']}")