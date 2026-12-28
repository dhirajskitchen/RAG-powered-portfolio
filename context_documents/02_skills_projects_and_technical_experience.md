# Skills, Projects, and Technical Experience

## Technical Skills

### Programming Languages

Answer:
I primarily use Python for AI, ML and Data Science projects, JavaScript for web development and Java for DSA.

Keywords:
Python, JavaScript, Java, C, C++, programming languages, coding languages

Alternate Terms:

- backend programming
- scripting
- software development

---

## Work Experience

Answer:
I have done two internships:

- AI Engineer Intern at Knight Tech AI (June 2026 – Present): I engineered the backend logic and integrated advanced LLM capabilities for the Knight research companion platform, and managed version control pipelines and optimization workflows to keep the team's code reliable.
- Backend Developer Intern at Vish Gyana Technology Solutions (May 2026 – June 2026): I developed Python projects, handled database design and integration, and improved application performance through debugging and optimization.

Keywords:
experience, internship, intern, job, work, employment, company, career, Knight Tech AI, Vish Gyana

---

## Frameworks and Tools

Answer:
I have worked with:

- LangChain
- Scikit-learn
- TensorFlow
- React
- FastAPI
- Express.js
- Django
- Node.js
- Git
- APIs

Keywords:
frameworks, libraries, tools, FastAPI, Django, React, Node.js, APIs, Git

---

## AI and Machine Learning

Answer:
My AI/ML experience includes:

- Working with computer vision models
- Working with traditional ML models
- Using LLM APIs
- Creating production-grade RAG-based agents

Keywords:
AI, ML, machine learning, LLM, GenAI, RAG, embeddings, vector database

Alternate Phrases:

- artificial intelligence
- generative AI
- large language models

---

# Projects

## Knight – AI Based Research Companion

Question: Explain this project

Answer:
This project was built to solve the time-consuming and error-prone process of academic research — reading large volumes of papers, validating ideas against existing evidence, and drafting papers with correct citations.

## Problem Statement:

Researchers and students spend a lot of time on literature review, checking whether an idea is novel or supported by evidence, and formatting papers in LaTeX. General-purpose LLMs often hallucinate citations, so the answers can't be trusted for research work.

## Tech Stack:

Python, LangChain, LLM APIs, FastAPI, vector database / embeddings, React, Git

## Architecture:

- Papers are ingested, chunked and embedded into a vector store
- A retrieval-augmented generation (RAG) pipeline fetches the most relevant passages for each query
- The LLM generates answers grounded only in the retrieved passages, with citations attached to each claim
- Separate modules handle literature review, evidence-based idea validation, paper analysis and automated LaTeX drafting
- A backend API layer serves these features to the frontend

## My Contributions:

- Engineered the backend logic and integrated LLM capabilities into the platform
- Built the citation-grounded RAG pipeline so every response traces back to a source
- Managed version control pipelines and optimization workflows to keep the team's code reliable

## Challenges Faced:

- Preventing hallucinated or mismatched citations in LLM responses
- Retrieving the right sections from long, dense research papers
- Generating LaTeX output that compiles cleanly and follows paper formatting

## Lessons Learned:

- Retrieval quality matters more than the choice of LLM for grounded answers
- Strict prompt design and output validation are essential for trustworthy AI tools
- Good Git workflows save a lot of time when multiple developers work on the same codebase

## What I Would Improve:

- Add an automated evaluation pipeline to measure citation accuracy and answer faithfulness
- Add reranking and better chunking strategies for long papers
- Add caching to reduce LLM API latency and cost

Keywords:
project, backend, APIs, AI, chatbot, database, architecture, deployment, RAG, LLM, research assistant

## Related Technologies:

- LangChain
- LLM APIs
- Vector databases and embeddings
- FastAPI
- LaTeX

---

## Curriculum Learning for Retinal Fundus Classification with Uncertainty Calibration

Question: Explain this project

Answer:
This project was built to solve the problem of detecting rare retinal diseases from fundus images, where standard models mostly learn the common diseases and miss the rare ones.

## Problem Statement:

The RFMiD dataset is multi-label and long-tailed — a few diseases have many images while many diseases have very few. Models trained normally are biased toward common classes and are often overconfident, which is risky in a medical setting.

## Tech Stack:

Python, TensorFlow / deep learning, DenseNet-121, Scikit-learn, NumPy, Matplotlib

## Architecture:

- A frozen, pretrained vessel-segmentation model produces a vessel map that is used as an attention prior
- A DenseNet-121 classifier uses this vessel-guided attention to focus on clinically relevant regions
- Curriculum learning trains the model from easier to harder samples
- Post-hoc calibration is applied after training so predicted probabilities better reflect real confidence

## My Contributions:

- Designed and built the vessel-guided, curriculum-trained classification pipeline
- Integrated the frozen vessel-segmentation attention prior into the DenseNet-121 model
- Applied post-hoc calibration and evaluated both classification performance and prediction reliability

## Challenges Faced:

- Severe class imbalance in the long-tailed dataset
- Designing a curriculum that actually helped rare-disease detection
- Balancing accuracy with well-calibrated confidence scores

## Lessons Learned:

- Overall accuracy can hide poor performance on rare classes, so per-class metrics are important
- Domain knowledge (like retinal vessels) can be used as a useful prior for the model
- In medical AI, how reliable a prediction is matters as much as the prediction itself

## What I Would Improve:

- Validate on external datasets to test generalization
- Add explainability methods like Grad-CAM to show clinicians what the model focuses on
- Try newer backbones such as vision transformers

Keywords:
project, AI, deep learning, computer vision, medical imaging, classification, calibration, architecture

## Related Technologies:

- TensorFlow
- DenseNet-121
- Curriculum learning
- Image segmentation
- Uncertainty calibration

---

## RAG-Based AI Persona Chatbot

Question: Explain this project

Answer:
This project was built to solve the problem of generic chatbot responses by creating a chatbot that answers in a personalized, context-aware way, grounded in a specific user's profile data.

## Problem Statement:

Normal LLM chatbots give generic answers and can make up details about a person. The goal was a persona chatbot whose answers are accurate and grounded in real profile data.

## Tech Stack:

Python, LangChain, LLM APIs, ChromaDB, BM25, embeddings

## Architecture:

- User profile data is chunked and stored in ChromaDB as embeddings
- Hybrid retrieval combines BM25 keyword search with vector similarity search
- Results from both retrievers are merged to get the most relevant context
- The LLM generates a response using the retrieved context and a persona prompt

## My Contributions:

- Built the hybrid retrieval pipeline combining BM25 and vector search
- Set up ChromaDB for storing and querying embeddings
- Designed the prompts so responses stay in persona and grounded in profile data

## Challenges Faced:

- Combining keyword and semantic search results in a balanced way
- Keeping the chatbot in persona without making up information
- Handling questions that the profile data doesn't cover

## Lessons Learned:

- Hybrid retrieval works better than pure vector search for exact terms like names and skills
- Grounding and clear fallback behaviour reduce hallucinations
- Prompt design has a big impact on response quality

## What I Would Improve:

- Add a reranking step after retrieval
- Add conversation memory for multi-turn chats
- Build an evaluation set to measure answer accuracy

Keywords:
project, backend, APIs, AI, chatbot, database, architecture, deployment, RAG, LLM, vector database

## Related Technologies:

- LangChain
- ChromaDB
- BM25
- Embeddings
- LLM APIs

---

## Chaotic Fractal-Based RNG Algorithm

Answer:
I developed a novel chaotic random number generator using polygon fractal geometry and nonlinear point-in-polygon mappings, proving positive Lyapunov exponents and topological entropy. I validated its randomness using NIST SP 800-22 and SP 800-90B, achieving 86.5% entropy efficiency and improved computational performance for cryptographic and stochastic-simulation applications.

Keywords:
random number generator, RNG, chaos theory, fractals, cryptography, research, NIST, entropy

---

## ML Based Disease Detection Research

Answer:
I built a computer vision model using the Bangladesh tomato leaves dataset and compared multiple machine learning models and preprocessing techniques to optimize disease classification accuracy.

Keywords:
tomato leaf disease, plant disease detection, computer vision, deep learning, machine learning, research, Python

---

# Hackathons and Competitions

## Glitchcon '25

Answer:
In March 2025 my team secured 2nd place at Glitchcon '25, a Data Science-based hackathon organized by ECDS VIT Chennai and Autonom8. We built CoinCradle, a personalized financial wellness platform that helps users understand and manage their finances. I was primarily responsible for its AI chatbot, which gives personalized financial recommendations based on users' income and expenditure patterns.

Keywords:
hackathon, competition, CoinCradle, financial wellness, fintech, 2nd place, award

---

## Smart India Hackathon 2025

Answer:
For Smart India Hackathon 2025 (September 2025, organized by the Ministry of Education's Innovation Cell, Government of India), I built Kisaan Pro, an AI-driven precision farming solution that uses IoT sensors, real-time analytics, automated irrigation, and multilingual mobile and web applications to optimize resource utilization and improve agricultural productivity.

Keywords:
SIH, hackathon, competition, Kisaan Pro, agriculture, farming, IoT

---

## ServiceNow HackNow

Answer:
In the ServiceNow HackNow hackathon (July 2026 – September 2026, organized by ServiceNow and Deloitte), I designed KYC360 AI, a ServiceNow-based retail banking onboarding and continuous KYC compliance platform. It integrates an AI Compliance Agent, Document Intelligence (OCR), and Predictive Intelligence to automate identity verification, AML screening, risk-based approval workflows, and periodic Re-KYC. It reduces onboarding time by 50% and manual effort by 40% while ensuring 99.9% regulatory compliance.

Keywords:
hackathon, competition, KYC360, KYC, banking, compliance, ServiceNow, AML

---

# Working Style

## Debugging & Problem Solving

Question: How do you debug problems?

Answer:
My debugging approach is usually:

1. Understand the error
2. Make one change at a time
3. Observe the change in the output

Story:
While building the RAG pipeline for Knight, the assistant sometimes gave answers with citations that didn't match the source content. Instead of changing the prompt and model all at once, I broke the pipeline into steps and checked each one separately — first the chunking, then the retrieved passages, then the final prompt sent to the LLM. I found that the retriever was returning chunks that were cut off mid-section, so the model was attaching citations to incomplete context. After fixing the chunking strategy and adding a check that every citation maps to a retrieved passage, the answers became properly grounded. This taught me to isolate each stage of a pipeline before trying to fix the whole thing.

Keywords:
debugging, troubleshooting, analytical thinking, root cause analysis

---

## Team Experience

Question: Have you worked in teams?

Answer:
I have worked in teams during multiple hackathons, in my internships and in my college projects.

## My collaboration style:

I like to make sure everyone agrees on the goal and splits up the work clearly at the start, then keep everyone updated through regular check-ins. At Knight Tech AI, I managed version control so the team could work in parallel without conflicts. In hackathons like Glitchcon '25, where my team won 2nd place, I focused on breaking the problem into parts, owning my piece fully, and helping teammates when they got stuck so we could deliver on time.

Keywords:
teamwork, collaboration, agile, leadership, communication
