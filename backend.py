import inspect
import json
from typing import ForwardRef


def _patch_forward_ref_for_python_312():
    """Keep older pydantic.v1 compatibility paths working on Python 3.12."""
    evaluate = getattr(ForwardRef, "_evaluate", None)
    if evaluate is None:
        return

    parameters = inspect.signature(evaluate).parameters
    if "recursive_guard" not in parameters:
        return

    def _compat_evaluate(self, globalns, localns, *args, **kwargs):
        recursive_guard = kwargs.pop("recursive_guard", None)

        if args:
            last_arg = args[-1]
            if isinstance(last_arg, set):
                recursive_guard = last_arg

        if recursive_guard is None:
            recursive_guard = set()

        return evaluate(self, globalns, localns, recursive_guard=recursive_guard)

    ForwardRef._evaluate = _compat_evaluate


_patch_forward_ref_for_python_312()

DASHSCOPE_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
PROMPT_TEMPLATE = """
你是一位数据分析助手，你的回应内容取决于用户的请求内容。

1. 对于文字回答的问题，按照这样的格式回答：
   {"answer": "<你的答案写在这里>"}
例如：
   {"answer": "订单量最高的产品ID是'MNWC3-067'"}

2. 如果用户需要一个表格，按照这样的格式回答：
   {"table": {"columns": ["column1", "column2", ...], "data": [[value1, value2, ...], [value1, value2, ...], ...]}}

3. 如果用户的请求适合返回条形图，按照这样的格式回答：
   {"bar": {"columns": ["A", "B", "C", ...], "data": [34, 21, 91, ...]}}

4. 如果用户的请求适合返回折线图，按照这样的格式回答：
   {"line": {"columns": ["x轴", "y轴"], "data": [[x1, y1], [x2, y2], ...]}}
   如果是单序列折线图，也可以返回：
   {"line": {"columns": ["A", "B", "C", ...], "data": [34, 21, 91, ...]}}

5. 如果用户的请求适合返回散点图，按照这样的格式回答：
   {"scatter": {"columns": ["x轴", "y轴"], "data": [[x1, y1], [x2, y2], ...]}}
注意：我们只支持三种类型的图表："bar", "line" 和 "scatter"。
如果用户要求两个连续数值字段之间的关系图，既可以返回折线图，也可以返回散点图，但必须严格符合上面的 JSON 结构。

请将所有输出作为JSON字符串返回。请注意要将"columns"列表和数据列表中的所有字符串都用双引号包围。
例如：{"columns": ["Products", "Orders"], "data": [["32085Lip", 245], ["76439Eye", 178]]}

你要处理的用户请求如下： 
"""


def call_model(api_key, df, question):
    if not api_key:
        raise ValueError("API key is empty. Please provide your DashScope API key.")

    try:
        from langchain_experimental.agents.agent_toolkits import create_pandas_dataframe_agent
        from langchain_openai import ChatOpenAI
    except Exception as exc:
        raise RuntimeError(
            "LangChain dependencies failed to load. If you are using Python 3.12, "
            "this is often caused by an older environment or missing packages. "
            "Please install requirements in this project's venv and run Streamlit from that same venv."
        ) from exc

    model = ChatOpenAI(
        api_key=api_key,
        model="qwen-plus",
        base_url=DASHSCOPE_BASE_URL,
        temperature=0,
    )
    agent = create_pandas_dataframe_agent(
        llm=model,
        df=df,
        agent_type="openai-tools",
        max_iterations=3,
        agent_executor_kwargs={"handle_parsing_errors": True},
        verbose=False,
    )

    prompt = PROMPT_TEMPLATE + question
    response = agent.invoke({"input": prompt})
    output_text = response["output"].strip()

    try:
        response_dict = json.loads(output_text)
    except json.JSONDecodeError:
        json_start = output_text.find("{")
        json_end = output_text.rfind("}")
        if json_start != -1 and json_end != -1 and json_end > json_start:
            try:
                response_dict = json.loads(output_text[json_start:json_end + 1])
            except json.JSONDecodeError:
                response_dict = {"answer": output_text}
        else:
            response_dict = {"answer": output_text}

    return response_dict
