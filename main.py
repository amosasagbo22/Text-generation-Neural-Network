import random
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, Activation, Dense, LSTM
from tensorflow.keras.optimizers import RMSprop

filepath = tf.keras.utils.get_file(
    'shakespeare.txt',
    'https://storage.googleapis.com/download.tensorflow.org/data/shakespeare.txt'
)
text = open(filepath, 'rb').read().decode(encoding='utf-8').lower()
text = text[300000:800000]

characters = sorted(set(text))
vocab_size = len(characters)

char_to_index = {char: i for i, char in enumerate(characters)}
index_to_char = {i: char for i, char in enumerate(characters)}

SEQ_LENGTH = 40
STEP_SIZE = 3


# sentences = []
# next_characters = []

# for i in range(0, len(text) - SEQ_LENGTH, STEP_SIZE):
#     sentences.append(text[i:i + SEQ_LENGTH])
#     next_characters.append(text[i + SEQ_LENGTH])

# x = np.zeros((len(sentences), SEQ_LENGTH, vocab_size), dtype=np.float32)
# y = np.zeros((len(sentences), vocab_size), dtype=np.float32)

# for i, sentence in enumerate(sentences):
#     for t, char in enumerate(sentence):
#         x[i, t, char_to_index[char]] = 1
#     y[i, char_to_index[next_characters[i]]] = 1

# model = Sequential([
#     Input(shape=(SEQ_LENGTH, vocab_size)),
#     LSTM(128),
#     Dense(vocab_size),
#     Activation('softmax')
# ])

# rms = RMSprop(learning_rate=0.01)
# model.compile(loss='categorical_crossentropy', optimizer=rms)

# model.fit(x, y, batch_size=256, epochs=4)
# print(x.shape)
# model.save('textgenerator.keras')

model=tf.keras.models.load_model("textgenerator.keras")

def sample(preds,temperature=1.0):
    preds=np.asarray(preds).astype('float64')
    preds=np.log(preds)/temperature
    exp_pred=np.exp(preds)
    preds=exp_pred/np.sum(exp_pred)
    probas=np.random.multinomial(1,preds,1)
    return np.argmax(probas)

def generate_text(length,temperature):
    start_index=random.randint(0,len(text)-SEQ_LENGTH-1)
    generated=''
    sentence=text[start_index:start_index +SEQ_LENGTH]
    generated+=sentence #why is generated before the sentence why not vice versa
    for i in range(length):
        x=np.zeros((1,SEQ_LENGTH,len(characters)))
        for t, character in enumerate(sentence):
            x[0,t,char_to_index[character]]=1

        predictions=model.predict(x,verbose=0)[0]
        next_index=sample(predictions,temperature)

        next_character=index_to_char[next_index]

        generated += next_character
        sentence=sentence[1:]+next_character
    return generated

print('-----02------')
print()

print('-----04------')
print(generate_text(300,0.4))

print('-----06------')
print(generate_text(300,0.6))

print('-----08------')
print(generate_text(300,0.8))

print('-----1------')
print(generate_text(300,1.0))
