from dotenv import load_dotenv
import datetime
from langchain_core.prompts import ChatMessagePromptTemplate, MessagesPlaceholder, ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langchain_core.output_parsers.openai_tools import JsonOutputToolsParser, PydanticToolsParser
from langchain_core.messages import HumanMessage
from schemas import AnswerQuestion

load_dotenv(override=True)

llm = ChatOpenAI(model="gpt-4")

parser = JsonOutputToolsParser(return_id=True)
parse_pydantic = PydanticToolsParser(tools=[AnswerQuestion])

actor_prompt_template = ChatPromptTemplate.from_messages([
    ("system","""You are an expert researcher.
Current Time = {time}
1. {first_instruction}
2. Reflect and critique your answer. Be severe to maximize improvement.
3. Recommend search queries to research information and improve the answer.
"""),
    MessagesPlaceholder(variable_name="messages"),
    ("system","Answer the user's question above using the required format.")
]).partial(time=lambda: datetime.datetime.now().isoformat())

first_responder_prompt_template = actor_prompt_template.partial(
    first_instruction="Provide a detailed 250-word answer."
)

first_responder = first_responder_prompt_template | llm.bind_tools(
    tools=[AnswerQuestion], tool_choice="AnswerQuestion"
)

# ---------- FIXED ENTRY POINT ----------
if __name__ == "__main__":
    human_message = HumanMessage(content="Write about an AI-powered SOC startup and list the needed capital.")
    
    chain = (
        first_responder_prompt_template
        | llm.bind_tools(tools=[AnswerQuestion], tool_choice="AnswerQuestion")
        | parse_pydantic
    )
    
    res = chain.invoke({"messages": [human_message]})

    print("--------------- RESULT ----------------")
    print(res[0].answer)
    print("Script executed successfully!")
