import pandas as pd
import streamlit as st
from backend import call_model


def draw_chart(chart_type, chart_data):
    # 根据返回的作图类型进行绘图
    columns = chart_data["columns"]
    data = chart_data["data"]

    if chart_type == "scatter":
        if len(columns) < 2:
            st.warning("散点图至少需要两列数据")
            return
        chart_df = pd.DataFrame(data, columns=columns)
        st.scatter_chart(chart_df, x=columns[0], y=columns[1])
    elif chart_type == "bar":
        if len(columns) != len(data):
            st.warning("条形图数据格式不正确")
            return
        chart_df = pd.DataFrame({"value": data}, index=columns)
        st.bar_chart(chart_df)
    elif chart_type == "line":
        if not data:
            st.warning("折线图数据为空")
            return

        if isinstance(data[0], list):
            if len(columns) < 2:
                st.warning("二维折线图至少需要两列字段")
                return
            chart_df = pd.DataFrame(data, columns=columns)
            chart_df = chart_df.sort_values(by=columns[0]).set_index(columns[0])
            st.line_chart(chart_df)
        else:
            if len(columns) != len(data):
                st.warning("折线图数据格式不正确")
                return
            chart_df = pd.DataFrame({"value": data}, index=columns)
            st.line_chart(chart_df)
    else:
        st.warning(f"暂不支持的图表类型: {chart_type}")


st.title("CSV ANALYSE TOOL")

with st.sidebar:
    api_key = st.text_input("DashScope API Key", type="password")
    st.markdown("[获取OpenAI API key](https://bailian.console.aliyun.com/cn-beijing?tab=model#/api-key)")

data = st.file_uploader("Upload a csv file", type="csv")
question = st.text_area("Ask a question about the csv", disabled=not data)
button = st.button("点击提问")

df = None
if data:
    df = pd.read_csv(data)
    st.session_state["df"] = df
    with st.expander("原始数据"):
        st.dataframe(df)
elif api_key and question and not data:
    st.info("请上传CSV文件")
    st.stop()

if data and button and not api_key:
    st.info("请输入API Key")
    st.stop()

if api_key and df is not None and question and button:
    try:
        with st.spinner("Thinking..."):
            response = call_model(api_key, df, question)

        if "answer" in response:
            st.write(response["answer"])
        elif "table" in response:
            table_df = pd.DataFrame(
                response["table"]["data"],
                columns=response["table"]["columns"],
            )
            st.dataframe(table_df)
        elif "scatter" in response:
            draw_chart("scatter", response["scatter"])
        elif "bar" in response:
            draw_chart("bar", response["bar"])
        elif "line" in response:
            draw_chart("line", response["line"])
        else:
            st.write(response)
    except Exception as exc:
        st.error(str(exc))
