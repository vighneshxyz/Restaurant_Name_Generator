import os
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain
from langchain.chains import SimpleSequentialChain
from langchain.chains import SequentialChain
from secret_key import gemini_key


os.environ['GOOGLE_API_KEY']=gemini_key

llm=ChatGoogleGenerativeAI(model='gemini-1.5-flash-latest',temperature=0.6) #here temperature tells us the creativty of the model




def generate_restaurant_name_and_items(cuisine):
    #chain 1:- Restaurant Name
    promt_template_name=PromptTemplate(
    input_variables = ['cuisine'],
    template="I want to open restaurant for {cuisine} food. Suggest one fancy name for this."
    )
    name_chain=LLMChain(llm=llm,prompt=promt_template_name,output_key='restaurant_name')

    #chain 2 :-Menu Items  
    promt_template_items=PromptTemplate(
        input_variables = ['restaurant_name'],
        template="Suggest some menu items for {restaurant_name}.Return as comma seperated"
    )
    food_items_chain=LLMChain(llm=llm,prompt=promt_template_items, output_key='menu_items')

    chain=SequentialChain(
        chains=[name_chain,food_items_chain],
        input_variables=['cuisine'],
        output_variables=['restaurant_name','menu_items']
    )

    response = chain({'cuisine':cuisine})
    return response 


if __name__ == "__main__":
    print(generate_restaurant_name_and_items("Italian"))
