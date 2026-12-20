import json

cells = {
    2: """tf.random.set_seed(42)
np.random.seed(42)

train_df = pd.read_csv('train-data.tsv', sep='\\t', header=None,
                       names=['label', 'message'])
valid_df = pd.read_csv('valid-data.tsv', sep='\\t', header=None,
                       names=['label', 'message'])

label_map = {'ham': 0, 'spam': 1}
y_train = train_df['label'].map(label_map).values
y_valid = valid_df['label'].map(label_map).values

vocab_size = 10000
vectorizer = tf.keras.layers.TextVectorization(
    max_tokens=vocab_size,
    output_sequence_length=50)
vectorizer.adapt(train_df['message'].values)

x_train = vectorizer(train_df['message'].values)
x_valid = vectorizer(valid_df['message'].values)

model = tf.keras.Sequential([
    tf.keras.layers.Embedding(vocab_size, 64, mask_zero=True),
    tf.keras.layers.GlobalAveragePooling1D(),
    tf.keras.layers.Dense(64, activation='relu'),
    tf.keras.layers.Dropout(0.3),
    tf.keras.layers.Dense(1, activation='sigmoid')
])

model.compile(optimizer='adam',
              loss='binary_crossentropy',
              metrics=['accuracy'])

history = model.fit(x_train, y_train,
                    epochs=20,
                    batch_size=64,
                    validation_data=(x_valid, y_valid),
                    verbose=0)
print('training complete')
""",
    3: """loss, accuracy = model.evaluate(x_valid, y_valid, verbose=0)
print('Validation accuracy:', accuracy)
""",
    4: """def predict_message(pred_text):
    probability = float(
        model.predict(vectorizer([pred_text]), verbose=0)[0][0])
    label = 'spam' if probability > 0.5 else 'ham'
    return [probability, label]
""",
}

with open('fcc_sms_text_classification.ipynb') as f:
    nb = json.load(f)

# tensorflow_datasets is not needed for this solution.
src0 = ''.join(nb['cells'][0]['source'])
keep = [line for line in src0.splitlines()
        if 'tensorflow_datasets' not in line
        and 'pip install' not in line]
nb['cells'][0]['source'] = chr(10).join(keep).splitlines(keepends=True)

for index, source in cells.items():
    nb['cells'][index]['source'] = source.splitlines(keepends=True)
    nb['cells'][index]['outputs'] = []
    nb['cells'][index]['execution_count'] = None

with open('fcc_sms_text_classification.ipynb', 'w') as f:
    json.dump(nb, f, indent=1)

print('notebook updated')
