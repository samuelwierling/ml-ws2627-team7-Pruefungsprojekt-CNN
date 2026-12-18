from core import a
import keras
import tensorflow as tf

seed = 7 # Teamnr.

def main():
    # at the start of every run
    keras.utils.set_random_seed(seed)
    tf.config.experimental.enable_op_determinism()
    
    a.a()


if __name__ == "__main__":
    main()
