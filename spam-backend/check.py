import tensorflow as tf
loaded=tf.saved_model.load("spam_model")
print(list(loaded.signatures.keys()))