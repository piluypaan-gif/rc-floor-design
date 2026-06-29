# app.py
# 水工钢筋混凝土单向板肋形楼盖辅助计算平台
# V0.4：加入次梁计算模块

import streamlit as st
import pandas as pd

from data_defaults import (
    MIN_REINFORCEMENT_RATIO,
    MIN_STIRRUP_RATIO,
    ANCHORAGE_LENGTH,
)

from state_manager import (
    init_app_state,
    reset_app_state,
    get_project_data,
    get_load_data,
    get_material_data,
    get_factor_data,
    save_all_data,
)

from layout_module import render_layout_page
from section_module import render_section_page
from plate_module import render_plate_page
from secondary_beam_module import render_secondary_beam_page
from main_beam_module import render_main_beam_page


st.set_page_config(
    page_title="RC Floor Design",
    page_icon="🏗️",
    layout="wide",
)


def render_top_title(title):
    """
    页面统一标题。
    """

    st.markdown(
        f"""
        <div style="
            background-color: white;
            padding: 24px 28px;
            border-left: 4px solid #1f4e79;
            border-radius: 4px;
            margin-bottom: 20px;
        ">
            <div style="font-size: 12px; color: #1f4e79; font-weight: 700;">
                RC FLOOR DESIGN
            </div>
            <div style="font-size: 32px; color: #1f2937; font-weight: 800; margin-top: 8px;">
                {title}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_basic_input_page():
    """
    基本参数输入页面。
    """

    render_top_title("基本参数输入")

    project = get_project_data()
    load = get_load_data()
    material = get_material_data()
    factors = get_factor_data()

    st.info("在本页面修改参数后，需要点击底部“保存全部输入参数”。后续结构布置、截面初估、板计算都会读取保存后的参数。")

    with st.form("basic_input_form"):
        st.markdown("#### 一、工程与结构尺寸")

        col1, col2, col3 = st.columns(3)

        with col1:
            group_name = st.text_input("组号 / 姓名", value=project["group_name"])
            L1_m = st.number_input("楼盖平面尺寸 L1 / m", value=float(project["L1_m"]), step=1.0)
            L2_m = st.number_input("楼盖平面尺寸 L2 / m", value=float(project["L2_m"]), step=1.0)
            column_grid_m = st.number_input("柱网尺寸 / m", value=float(project["column_grid_m"]), step=0.5)

        with col2:
            slab_thickness_mm = st.number_input("板厚 h / mm", value=int(project["slab_thickness_mm"]), step=5)
            slab_cover_mm = st.number_input("板保护层厚度 / mm", value=int(project["slab_cover_mm"]), step=5)
            slab_bearing_length_mm = st.number_input("板搁置长度 / mm", value=int(project["slab_bearing_length_mm"]), step=10)

        with col3:
            wall_thickness_mm = st.number_input("墙体厚度 / mm", value=int(project["wall_thickness_mm"]), step=10)
            column_size_mm = st.number_input("柱截面尺寸 / mm", value=int(project["column_size_mm"]), step=10)
            beam_bearing_length_mm = st.number_input("梁搁置长度 / mm", value=int(project["beam_bearing_length_mm"]), step=10)

        st.markdown("#### 二、梁截面尺寸")

        col4, col5 = st.columns(2)

        with col4:
            secondary_beam_b_mm = st.number_input("次梁宽 b / mm", value=int(project["secondary_beam_b_mm"]), step=10)
            secondary_beam_h_mm = st.number_input("次梁高 h / mm", value=int(project["secondary_beam_h_mm"]), step=10)

        with col5:
            main_beam_b_mm = st.number_input("主梁宽 b / mm", value=int(project["main_beam_b_mm"]), step=10)
            main_beam_h_mm = st.number_input("主梁高 h / mm", value=int(project["main_beam_h_mm"]), step=10)
            beam_cover_mm = st.number_input("梁保护层厚度 / mm", value=int(project["beam_cover_mm"]), step=5)

        st.markdown("#### 三、荷载参数")

        col6, col7, col8 = st.columns(3)

        with col6:
            rc_unit_weight_kN_m3 = st.number_input(
                "钢筋混凝土重度 / kN/m³",
                value=float(load["rc_unit_weight_kN_m3"]),
                step=0.5,
            )
            terrazzo_load_kN_m2 = st.number_input(
                "水磨石面层 / kN/m²",
                value=float(load["terrazzo_load_kN_m2"]),
                step=0.05,
            )

        with col7:
            plaster_unit_weight_kN_m3 = st.number_input(
                "石灰砂浆重度 / kN/m³",
                value=float(load["plaster_unit_weight_kN_m3"]),
                step=0.5,
            )
            plaster_thickness_m = st.number_input(
                "石灰砂浆厚度 / m",
                value=float(load["plaster_thickness_m"]),
                step=0.001,
                format="%.3f",
            )

        with col8:
            live_load_kN_m2 = st.number_input(
                "楼面活荷载 / kN/m²",
                value=float(load["live_load_kN_m2"]),
                step=0.5,
            )

        st.markdown("#### 四、材料参数")

        col9, col10, col11 = st.columns(3)

        with col9:
            concrete_grade = st.text_input("混凝土等级", value=material["concrete_grade"])
            fc_N_mm2 = st.number_input("混凝土 fc / N/mm²", value=float(material["fc_N_mm2"]), step=0.1)
            ft_N_mm2 = st.number_input("混凝土 ft / N/mm²", value=float(material["ft_N_mm2"]), step=0.05)

        with col10:
            slab_rebar_grade = st.text_input("板筋等级", value=material["slab_rebar_grade"])
            slab_rebar_fy_N_mm2 = st.number_input(
                "板筋 fy / N/mm²",
                value=int(material["slab_rebar_fy_N_mm2"]),
                step=10,
            )
            beam_main_rebar_grade = st.text_input("梁纵筋等级", value=material["beam_main_rebar_grade"])
            beam_main_rebar_fy_N_mm2 = st.number_input(
                "梁纵筋 fy / N/mm²",
                value=int(material["beam_main_rebar_fy_N_mm2"]),
                step=10,
            )

        with col11:
            stirrup_grade = st.text_input("箍筋等级", value=material["stirrup_grade"])
            stirrup_fyv_N_mm2 = st.number_input(
                "箍筋 fyv / N/mm²",
                value=int(material["stirrup_fyv_N_mm2"]),
                step=10,
            )

        st.markdown("#### 五、安全系数与荷载分项系数")

        col12, col13, col14 = st.columns(3)

        with col12:
            gamma0 = st.number_input("结构安全系数 γ0", value=float(factors["gamma0"]), step=0.05)
            gammaG_unfavorable = st.number_input(
                "恒荷载分项系数 γG，不利",
                value=float(factors["gammaG_unfavorable"]),
                step=0.05,
            )

        with col13:
            gammaG_favorable = st.number_input(
                "恒荷载分项系数 γG，有利",
                value=float(factors["gammaG_favorable"]),
                step=0.05,
            )
            gammaQ_general = st.number_input(
                "一般可变荷载分项系数 γQ1",
                value=float(factors["gammaQ_general"]),
                step=0.05,
            )

        with col14:
            gammaQ_controlled = st.number_input(
                "可控制可变荷载分项系数 γQ2",
                value=float(factors["gammaQ_controlled"]),
                step=0.05,
            )

        submitted = st.form_submit_button("保存全部输入参数", type="primary")

    if submitted:
        new_project = {
            "group_name": group_name,

            "L1_m": L1_m,
            "L2_m": L2_m,
            "column_grid_m": column_grid_m,

            "slab_thickness_mm": slab_thickness_mm,
            "slab_cover_mm": slab_cover_mm,
            "slab_bearing_length_mm": slab_bearing_length_mm,

            "secondary_beam_b_mm": secondary_beam_b_mm,
            "secondary_beam_h_mm": secondary_beam_h_mm,

            "main_beam_b_mm": main_beam_b_mm,
            "main_beam_h_mm": main_beam_h_mm,

            "column_size_mm": column_size_mm,
            "wall_thickness_mm": wall_thickness_mm,
            "beam_bearing_length_mm": beam_bearing_length_mm,
            "beam_cover_mm": beam_cover_mm,
        }

        new_load = {
            "rc_unit_weight_kN_m3": rc_unit_weight_kN_m3,
            "terrazzo_load_kN_m2": terrazzo_load_kN_m2,
            "plaster_unit_weight_kN_m3": plaster_unit_weight_kN_m3,
            "plaster_thickness_m": plaster_thickness_m,
            "live_load_kN_m2": live_load_kN_m2,
        }

        new_material = {
            "concrete_grade": concrete_grade,
            "fc_N_mm2": fc_N_mm2,
            "ft_N_mm2": ft_N_mm2,

            "slab_rebar_grade": slab_rebar_grade,
            "slab_rebar_fy_N_mm2": slab_rebar_fy_N_mm2,

            "beam_main_rebar_grade": beam_main_rebar_grade,
            "beam_main_rebar_fy_N_mm2": beam_main_rebar_fy_N_mm2,

            "stirrup_grade": stirrup_grade,
            "stirrup_fyv_N_mm2": stirrup_fyv_N_mm2,
        }

        new_factors = {
            "gamma0": gamma0,
            "gammaG_unfavorable": gammaG_unfavorable,
            "gammaG_favorable": gammaG_favorable,
            "gammaQ_general": gammaQ_general,
            "gammaQ_controlled": gammaQ_controlled,
        }

        save_all_data(new_project, new_load, new_material, new_factors)

        st.success("参数已保存。结构布置方案、截面初估和后续计算将使用新的输入参数。")
        st.warning("由于基本参数已修改，原先应用的结构布置方案和截面初估结果已自动清除，需要重新应用。")

    st.divider()

    if st.button("恢复默认参数"):
        reset_app_state()
        st.success("已恢复默认参数。请刷新页面或重新进入本页面查看。")


def render_current_data_page():
    """
    当前参数查看页面。
    """

    render_top_title("当前参数总览")

    project = get_project_data()
    load = get_load_data()
    material = get_material_data()
    factors = get_factor_data()

    st.caption(f"当前组号：{project['group_name']}")

    st.markdown("#### 工程与截面参数")
    st.dataframe(
        pd.DataFrame(list(project.items()), columns=["参数", "取值"]),
        use_container_width=True,
        hide_index=True,
    )

    st.markdown("#### 荷载参数")
    st.dataframe(
        pd.DataFrame(list(load.items()), columns=["参数", "取值"]),
        use_container_width=True,
        hide_index=True,
    )

    st.markdown("#### 材料参数")
    st.dataframe(
        pd.DataFrame(list(material.items()), columns=["参数", "取值"]),
        use_container_width=True,
        hide_index=True,
    )

    st.markdown("#### 安全系数与分项系数")
    st.dataframe(
        pd.DataFrame(list(factors.items()), columns=["参数", "取值"]),
        use_container_width=True,
        hide_index=True,
    )


def render_rule_page():
    """
    规范参数页面。
    """

    render_top_title("规范参数库")

    st.markdown("#### 最小配筋率")

    rebar_df = pd.DataFrame(
        [
            ["HPB300 板", "ρmin", "0.25%", MIN_REINFORCEMENT_RATIO["HPB300_slab"]],
            ["HPB300 梁", "ρmin", "0.20%", MIN_REINFORCEMENT_RATIO["HPB300_beam"]],
            ["HRB335 板", "ρmin", "0.20%", MIN_REINFORCEMENT_RATIO["HRB335_slab"]],
            ["HRB335 梁", "ρmin", "0.15%", MIN_REINFORCEMENT_RATIO["HRB335_beam"]],
        ],
        columns=["对象", "符号", "百分数", "小数形式"],
    )

    st.dataframe(rebar_df, use_container_width=True, hide_index=True)

    st.markdown("#### 最小配箍率")

    stirrup_df = pd.DataFrame(
        [
            ["HPB300", "ρsv,min", "0.12%", MIN_STIRRUP_RATIO["HPB300"]],
            ["HRB335", "ρsv,min", "0.10%", MIN_STIRRUP_RATIO["HRB335"]],
        ],
        columns=["箍筋等级", "符号", "百分数", "小数形式"],
    )

    st.dataframe(stirrup_df, use_container_width=True, hide_index=True)

    st.markdown("#### 钢筋锚固长度")

    anchorage_df = pd.DataFrame(
        [
            ["HPB300", "C20", ANCHORAGE_LENGTH["HPB300_C20"]],
            ["HRB335", "C20", ANCHORAGE_LENGTH["HRB335_C20"]],
        ],
        columns=["钢筋等级", "混凝土等级", "基本锚固长度"],
    )

    st.dataframe(anchorage_df, use_container_width=True, hide_index=True)


def render_layout_wrapper():
    render_top_title("结构布置方案")
    render_layout_page()


def render_section_wrapper():
    render_top_title("截面初估")
    render_section_page()


def render_plate_wrapper():
    render_top_title("板计算")
    render_plate_page()


def render_secondary_beam_wrapper():
    render_top_title("次梁计算")
    render_secondary_beam_page()

def render_main_beam_wrapper():
    render_top_title("主梁计算")
    render_main_beam_page()


def render_note_page():
    render_top_title("程序说明")

    st.markdown(
        """
        当前版本为 V0.4。

        本版本新增次梁计算模块。

        当前功能：

        1. 基本参数输入；
        2. 当前参数总览；
        3. 结构布置候选方案；
        4. 学生采用方案选择；
        5. 截面尺寸初估校核；
        6. 规范参数库展示；
        7. 板荷载计算；
        8. 板计算跨度；
        9. 板弯矩计算；
        10. 板受弯配筋计算；
        11. 次梁荷载、跨度、内力计算；
        12. 次梁正截面 As 计算；
        13. 次梁斜截面 Asv/s 计算。

        下一步进入 V0.5：主梁计算模块。
        """
    )


def main():
    init_app_state()

    page = st.sidebar.radio(
        "功能菜单",
        [
            "基本参数输入",
            "当前参数总览",
            "结构布置方案",
            "截面初估",
            "规范参数库",
            "板计算",
            "次梁计算",
            "主梁计算",
            "程序说明",
        ],
    )

    if page == "基本参数输入":
        render_basic_input_page()
    elif page == "当前参数总览":
        render_current_data_page()
    elif page == "结构布置方案":
        render_layout_wrapper()
    elif page == "截面初估":
        render_section_wrapper()
    elif page == "规范参数库":
        render_rule_page()
    elif page == "板计算":
        render_plate_wrapper()
    elif page == "次梁计算":
        render_secondary_beam_wrapper()
    elif page == "主梁计算":
        render_main_beam_wrapper()
    elif page == "程序说明":
        render_note_page()


if __name__ == "__main__":
    main()