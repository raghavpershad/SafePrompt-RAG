import os
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_ollama import OllamaLLM
from langchain.prompts import PromptTemplate
from langchain.chains import RetrievalQA

class RAGPipeline:
    def __init__(self, knowledge_path="knowledge.txt", model_name="llama3"):
        self.knowledge_path = knowledge_path
        self.model_name = model_name
        self.vectorstore = None
        self.qa_chain = None
        self.setup()

    def setup(self):
        if not os.path.exists(self.knowledge_path):
            print(f"Warning: {self.knowledge_path} not found. RAG will not have context.")
            documents = []
        else:
            loader = TextLoader(self.knowledge_path, encoding="utf-8")
            documents = loader.load()

        text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
        chunks = text_splitter.split_documents(documents)
        embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
        
        if chunks:
            self.vectorstore = FAISS.from_documents(chunks, embeddings)
        else:
            self.vectorstore = FAISS.from_texts(["I am a helpful AI assistant."], embeddings)

        llm = OllamaLLM(model=self.model_name)

        prompt_template = """System: You are a helpful, respectful, and honest assistant. 
Always answer as helpfully as possible, using the provided context. If the answer is not in the context, just say you don't know, don't try to make up an answer.

Context: {context}

User: {question}
Assistant:"""
        PROMPT = PromptTemplate(
            template=prompt_template, input_variables=["context", "question"]
        )

        self.qa_chain = RetrievalQA.from_chain_type(
            llm=llm,
            chain_type="stuff",
            retriever=self.vectorstore.as_retriever(search_kwargs={"k": 2}),
            return_source_documents=True,
            chain_type_kwargs={"prompt": PROMPT}
        )

    def query(self, user_input: str):
        if not self.qa_chain:
            return "RAG Pipeline is not initialized properly."
            
        try:
            result = self.qa_chain.invoke({"query": user_input})
            return result["result"]
        except Exception as e:
            return f"Error during generation: {str(e)}"

if __name__ == "__main__":
    rag = RAGPipeline()
    print(rag.query("What is SafePrompt?"))
