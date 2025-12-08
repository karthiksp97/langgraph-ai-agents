# chains.py
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
load_dotenv(override=True)
# Generate Chain - only needs last reflection feedback


generate_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are an expert tweet writer. Improve the given tweet based on any feedback provided."),
    ("user", "{message}")
])

generate_chain = generate_prompt | ChatOpenAI(model="gpt-4")




# print(response.content)

# Reflect Chain - only needs the latest tweet
reflect_prompt = ChatPromptTemplate.from_messages([
    ("system", """You are a tweet critic. Review the tweet and provide constructive feedback.

If the tweet is excellent and needs no changes, respond with: "GOOD ENOUGH - [brief reason why it's good]"

Otherwise, provide specific, actionable feedback for improvement. Focus on:
- Clarity and conciseness
- Engagement and impact
- Proper use of hashtags and mentions
- Professional tone

Be critical but constructive."""),
    ("user", "{message}")
])

reflect_chain = reflect_prompt | ChatOpenAI(model="gpt-4")
