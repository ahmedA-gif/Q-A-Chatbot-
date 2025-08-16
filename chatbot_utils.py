# chatbot_utils.py
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import nltk
from nltk.stem import WordNetLemmatizer
from nltk.corpus import stopwords
import string
import os

# Download NLTK resources
nltk.download('punkt')
nltk.download('wordnet')
nltk.download('stopwords')

# Initialize lemmatizer and stopwords
lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words('english'))

def preprocess_text(text):
    """Preprocess text by lowercasing, removing punctuation, stopwords, and lemmatizing"""
    text = text.lower()
    text = text.translate(str.maketrans('', '', string.punctuation))
    tokens = nltk.word_tokenize(text)
    processed_tokens = [lemmatizer.lemmatize(token) for token in tokens if token not in stop_words]
    return ' '.join(processed_tokens)

def create_default_knowledge_base(domain):
    """Create default knowledge bases for each domain"""
    default_data = {
        'healthcare': {
            'question': [
                'What are the symptoms of COVID-19?',
                'How can I lower my blood pressure?',
                'What is a healthy diet?',
                'How often should I exercise?',
                'What are the benefits of meditation?'
            ],
            'answer': [
                'Common COVID-19 symptoms include fever, cough, fatigue, and loss of taste or smell. Severe cases may cause difficulty breathing.',
                'To lower blood pressure: reduce salt intake, exercise regularly, maintain healthy weight, limit alcohol, and manage stress.',
                'A healthy diet includes fruits, vegetables, whole grains, lean proteins, and healthy fats. Limit processed foods and sugars.',
                'Adults should aim for at least 150 minutes of moderate exercise or 75 minutes of vigorous exercise per week, plus strength training.',
                'Meditation benefits include reduced stress, improved focus, better emotional health, enhanced self-awareness, and may lower blood pressure.'
            ]
        },
        # ... (keep the rest of your domain data the same)
    }
    
    df = pd.DataFrame(default_data[domain])
    df.to_csv(f"knowledge_bases/{domain}.csv", index=False)

def initialize_chatbot(domain):
    """Initialize chatbot for a specific domain"""
    kb_path = f"knowledge_bases/{domain}.csv"
    
    # Create knowledge base directory if it doesn't exist
    os.makedirs("knowledge_bases", exist_ok=True)
    
    # Load or create knowledge base
    if not os.path.exists(kb_path):
        create_default_knowledge_base(domain)
    
    knowledge_base = pd.read_csv(kb_path)
    knowledge_base['processed_question'] = knowledge_base['question'].apply(preprocess_text)
    
    # Initialize TF-IDF vectorizer
    vectorizer = TfidfVectorizer()
    question_vectors = vectorizer.fit_transform(knowledge_base['processed_question'])
    
    return {
        'knowledge_base': knowledge_base,
        'vectorizer': vectorizer,
        'question_vectors': question_vectors
    }

def get_response(chatbot_data, user_input):
    """Get response from chatbot based on user input"""
    processed_input = preprocess_text(user_input)
    input_vector = chatbot_data['vectorizer'].transform([processed_input])
    similarities = cosine_similarity(input_vector, chatbot_data['question_vectors'])
    most_similar_idx = similarities.argmax()
    similarity_score = similarities[0, most_similar_idx]
    
    if similarity_score < 0.2:
        return "I'm not sure about that. Could you try asking differently or be more specific?"
    
    return chatbot_data['knowledge_base'].iloc[most_similar_idx]['answer']