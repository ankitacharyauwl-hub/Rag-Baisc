from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate
# Loading PDF
loader = PyPDFLoader("Franchise_Operations_Compliance_Policy.pdf")
docs= loader.load()
# setting environment
load_dotenv()
llm = ChatOpenAI(model="gpt-4o-mini")
embeddings = OpenAIEmbeddings(model = "text-embedding-3-small")
# chunking
text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000,chunk_overlap=200)
text_chunks = text_splitter.split_documents(docs)
#Vector DataBase
vector_store = FAISS.from_documents(text_chunks, embeddings)
# System prompt
sys_prompt = ("You are an expert compliance assistant specializing in franchise operations.\n"
    "Answer the user's question using exclusively the provided context below. "
    "If you do not know the answer or if it is not explicitly stated in the context, "
    "say 'I cannot find that information in the compliance policy.' Do not make assumptions.\n\n"
    "Context:\n{context}")
prompt = ChatPromptTemplate.from_messages([("system", sys_prompt),("human", "{input}")])
question_answer_chain = create_stuff_documents_chain(llm, prompt)
# create_retrieval_chain orchestrates the retriever lookup and passes the result to the QA chain
retriever = vector_store.as_retriever()
rag_chain = create_retrieval_chain(retriever, question_answer_chain)
# 8. Execution Example
if __name__ == "__main__":
    query = "What are the penalties for non-compliance with SOPs ?"
    
    response = rag_chain.invoke({"input": query})
    
    print(f"--- Query: {query} ---\n")
    print(response["answer"])