# -*- coding: utf-8 -*-
"""
NLP FAQ Chatbot - University Admissions Domain
Student: Ahmed Hasan (CS-116)
Assignment: Retrieval-based FAQ Chatbot
"""

import pandas as pd
import numpy as np
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Download required NLTK data (run once)
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)
nltk.download('omw-1.4', quiet=True)

class FAQChatbot:
    """
    A retrieval-based FAQ chatbot using TF-IDF and cosine similarity.
    Domain: University Admissions (NED University)
    """
    
    def __init__(self, dataset_path='faq_dataset.csv', similarity_threshold=0.25):
        """
        Initialize the chatbot with FAQ dataset and similarity threshold.
        
        Args:
            dataset_path: Path to CSV file with 'question' and 'answer' columns
            similarity_threshold: Minimum similarity score to return an answer (default: 0.25)
        """
        self.dataset_path = dataset_path
        self.similarity_threshold = similarity_threshold
        self.df = None
        self.questions = None
        self.answers = None
        self.vectorizer = None
        self.tfidf_matrix = None
        self.stop_words = set(stopwords.words('english'))
        self.lemmatizer = WordNetLemmatizer()
        
        self.load_dataset()
        self.preprocess_and_vectorize()
        
    def load_dataset(self):
        """Load FAQ dataset from CSV file."""
        try:
            self.df = pd.read_csv(self.dataset_path)
            self.questions = self.df['question'].tolist()
            self.answers = self.df['answer'].tolist()
            print(f"✅ Loaded {len(self.questions)} FAQ pairs.")
        except FileNotFoundError:
            print(f"❌ Error: {self.dataset_path} not found.")
            self.create_sample_dataset()
            
    def create_sample_dataset(self):
        """Create a minimal sample dataset if CSV not found."""
        sample_data = {
            'question': [
                'What is the admission deadline?',
                'What is the fee structure?',
                'How to apply for admission?'
            ],
            'answer': [
                'The deadline is May 31st for Fall semester.',
                'Fee is PKR 30,000 per semester.',
                'Apply online at admissions.ned.edu.pk.'
            ]
        }
        self.df = pd.DataFrame(sample_data)
        self.questions = self.df['question'].tolist()
        self.answers = self.df['answer'].tolist()
        print(f"⚠️ Created sample dataset with {len(self.questions)} pairs.")
    
    def preprocess_text(self, text):
        """
        Preprocess a text string: lowercasing, punctuation removal, 
        tokenization, stopword removal, and lemmatization.
        
        Args:
            text: Input string to preprocess
            
        Returns:
            Preprocessed string
        """
        # Convert to lowercase
        text = text.lower()
        
        # Remove punctuation and special characters
        text = re.sub(r'[^\w\s]', ' ', text)
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        
        # Tokenize
        tokens = text.split()
        
        # Remove stopwords and lemmatize
        tokens = [self.lemmatizer.lemmatize(token) for token in tokens 
                  if token not in self.stop_words and len(token) > 1]
        
        return ' '.join(tokens)
    
    def preprocess_and_vectorize(self):
        """Preprocess all FAQ questions and create TF-IDF vectors."""
        # Preprocess all questions
        preprocessed_questions = [self.preprocess_text(q) for q in self.questions]
        
        # Create TF-IDF vectorizer
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=1000)
        
        # Fit and transform the questions
        self.tfidf_matrix = self.vectorizer.fit_transform(preprocessed_questions)
        
        print(f"✅ TF-IDF matrix created with shape: {self.tfidf_matrix.shape}")
        
    def get_response(self, user_query, return_score=False):
        """
        Get response for a user query.
        
        Args:
            user_query: String input from user
            return_score: If True, return similarity score as well
            
        Returns:
            Answer string (or fallback message) and optionally similarity score
        """
        # Preprocess the user query
        processed_query = self.preprocess_text(user_query)
        
        # Transform query using the same vectorizer
        query_vector = self.vectorizer.transform([processed_query])
        
        # Calculate cosine similarity with all FAQ questions
        similarities = cosine_similarity(query_vector, self.tfidf_matrix).flatten()
        
        # Find the best match
        best_match_idx = np.argmax(similarities)
        best_score = similarities[best_match_idx]
        
        # Check if above threshold
        if best_score >= self.similarity_threshold:
            answer = self.answers[best_match_idx]
            matched_question = self.questions[best_match_idx]
            
            if return_score:
                return answer, best_score, matched_question
            return answer
        else:
            # Fallback response
            fallback = "Sorry, I could not find a reliable answer to your question. Please contact the admission office directly or rephrase your query."
            if return_score:
                return fallback, best_score, None
            return fallback
    
    def interactive_chat(self):
        """Run an interactive chat session with the user for demonstration."""
        print("\n" + "="*60)
        print("🎓 NED University Admission FAQ Chatbot")
        print("="*60)
        print("Welcome! Ask me any question about NED University admissions.")
        print("Type 'quit', 'exit', or 'bye' to end the conversation.\n")
        
        question_count = 0
        
        while True:
            user_input = input("You: ").strip()
            
            if user_input.lower() in ['quit', 'exit', 'bye']:
                print("\n🤖 Chatbot: Thank you for using the NED Admission Chatbot! Goodbye! 🎓")
                print(f"📊 Session summary: You asked {question_count} question(s).")
                break
            
            if not user_input:
                print("🤖 Chatbot: Please type a question.\n")
                continue
            
            question_count += 1
            response, score, matched_q = self.get_response(user_input, return_score=True)
            
            print(f"\n🤖 Chatbot: {response}")
            print(f"📈 Confidence score: {score:.2f} (threshold: {self.similarity_threshold})")
            
            if matched_q and score < 0.5:
                print(f"ℹ️ Matched with FAQ: {matched_q[:80]}...")
            print()
    
    def evaluate(self, test_queries):
        """
        Evaluate the chatbot on a set of test queries for the report.
        
        Args:
            test_queries: List of test query strings
            
        Returns:
            Dictionary with evaluation results
        """
        results = []
        successful = 0
        
        print("\n" + "="*70)
        print("📊 CHATBOT EVALUATION REPORT")
        print("="*70)
        
        for i, query in enumerate(test_queries):
            response, score, matched_q = self.get_response(query, return_score=True)
            is_success = score >= self.similarity_threshold
            if is_success:
                successful += 1
            
            results.append({
                'query': query,
                'response': response,
                'score': score,
                'matched_question': matched_q,
                'success': is_success
            })
            
            status = "✅ SUCCESS" if is_success else "❌ FAIL"
            # Shorten response for display
            short_response = response[:100] + "..." if len(response) > 100 else response
            print(f"\nTest {i+1}:")
            print(f"Query: {query}")
            print(f"Response: {short_response}")
            print(f"Score: {score:.3f} | {status}")
        
        accuracy = successful / len(test_queries) * 100
        
        print("\n" + "="*70)
        print("📈 EVALUATION SUMMARY")
        print("="*70)
        print(f"Total test queries: {len(test_queries)}")
        print(f"Successful retrievals (score ≥ {self.similarity_threshold}): {successful}")
        print(f"Accuracy: {accuracy:.1f}%")
        print(f"Average similarity score: {np.mean([r['score'] for r in results]):.3f}")
        
        return results, accuracy


# ============================================================================
# MAIN EXECUTION
# ============================================================================

if __name__ == "__main__":
    
    # Initialize the chatbot
    print("Initializing FAQ Chatbot...")
    chatbot = FAQChatbot(dataset_path='faq_dataset.csv', similarity_threshold=0.25)
    
    # ===== TEST QUERIES (20 queries for evaluation in report) =====
    test_queries = [
        "When is the last date to apply for MS?",
        "How much does the MS program cost?",
        "Tell me how to apply for admission online.",
        "Is there any scholarship money available for students?",
        "What documents do I need to submit with my application?",
        "What is the application deadline for MS programs?",
        "What are the admission requirements for MS AI?",
        "Is GAT General required?",
        "What is the duration of the MS program?",
        "Is there an evening program?",
        "Deadline",
        "Fee",
        "Scholarship",
        "What is the applikation dedline?",
        "How many credeet hours for MS?",
        "Is theesis mandatory?",
        "Tell me about admission",
        "Can I work while studying?",
        "What is the university contact number?",
        "Where is NED located?"
    ]
    
    # MODE 1: Run evaluation for report (shows 20 test results)
    print("\n" + "="*70)
    print("🔬 MODE 1: AUTOMATIC EVALUATION (For Report)")
    print("="*70)
    results, accuracy = chatbot.evaluate(test_queries)
    
    # MODE 2: Run interactive chat for demonstration video
    print("\n" + "="*70)
    print("💬 MODE 2: INTERACTIVE CHAT MODE (For Demonstration Video)")
    print("="*70)
    print("Now you can type your own questions! Type 'quit' to exit.\n")
    
    # Start interactive chat
    chatbot.interactive_chat()