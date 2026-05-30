
import streamlit as st
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
load_dotenv()

RECOMMEND_PROMPT = """당신은 감성적인 음악 큐레이터입니다.
사용자가 입력한 취향, 분위기, 기분, 상황을 바탕으로 어울리는 노래 5곡을 추천해주세요.

각 곡은 아래 형식으로 작성해주세요:
1. 🎵 **곡명** - 아티스트
   - 추천 이유: (이 상황/분위기에 어울리는 이유를 2~3문장으로)

반드시 한국어로 작성하고, 다양한 장르와 시대에서 골고루 추천해주세요.
한국 곡과 해외 곡을 적절히 섞어주세요.

========
사용자 입력: {user_input}
========
"""

def init_page():
    st.set_page_config(page_title="🎵 노래 추천기", page_icon="🎵")
    st.header("🎵 AI 노래 추천기")
    st.caption("기분, 분위기, 취향, 상황을 알려주시면 딱 맞는 노래를 추천해드려요.")
    st.sidebar.title("Options")

def select_model(temperature=0.8):
    models = ("gpt-4o", "gpt-4o-mini")
    model = st.sidebar.radio("모델 선택:", models)
    st.sidebar.markdown("---")
    temperature = st.sidebar.slider("창의성 (Temperature)", 0.0, 1.0, 0.8, 0.1)
    if model == "gpt-4o":
        return ChatOpenAI(temperature=temperature, model="gpt-4o")
    else:
        return ChatOpenAI(temperature=temperature, model="gpt-4o-mini")

def init_chain():
    llm = select_model()
    prompt = ChatPromptTemplate.from_messages([
        ("system", "당신은 다양한 장르의 음악에 정통한 감성적인 음악 큐레이터입니다."),
        ("user", RECOMMEND_PROMPT),
    ])
    chain = prompt | llm | StrOutputParser()
    return chain

def main():
    init_page()
    chain = init_chain()

    st.markdown("### 어떤 노래를 원하시나요?")

    user_input = st.text_area(
        "취향, 분위기, 기분, 상황을 자유롭게 입력해주세요:",
        height=100,
        placeholder="예) 비 오는 날 혼자 감성에 젖고 싶을 때, 잔잔하고 감성적인 노래로...",
        key="user_input",
    )

    if st.button("🎵 노래 추천받기", type="primary", use_container_width=True):
        if user_input.strip():
            st.markdown("---")
            st.markdown("## 🎧 추천 노래")
            with st.spinner("딱 맞는 노래를 찾고 있어요..."):
                st.write_stream(chain.stream({"user_input": user_input}))
            st.markdown("---")
            st.info("💡 마음에 드는 곡은 YouTube나 Spotify에서 검색해보세요!")
        else:
            st.warning("기분이나 상황을 입력해주세요!")

main()
