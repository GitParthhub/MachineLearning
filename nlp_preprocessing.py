import nltk
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('punkt_tab')
import string
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import PorterStemmer
from nltk.stem import WordNetLemmatizer
text="Natural Language Processing (NLP) is a fascinating field of Artificial Intelligence that focuses on the interaction between computers and humans through natural language. It involves various techniques such as tokenization, stop word removal, lemmatization, and stemming to process and analyze text data effectively!!!"
text=text.lower()
text=text.translate(str.maketrans('','',string.punctuation))
tokens=word_tokenize(text)
stop_words=set(stopwords.words('english'))
filtered_tokens=[word for word in tokens if word not in stop_words ]
stemmer=PorterStemmer()
stemmed_tokens=[stemmer.stem(word) for word in filtered_tokens]
print(stemmed_tokens)
lemmatizer=WordNetLemmatizer()
lemmetized_tokens=[lemmatizer.lemmatize(word) for word in filtered_tokens]
print(lemmetized_tokens)