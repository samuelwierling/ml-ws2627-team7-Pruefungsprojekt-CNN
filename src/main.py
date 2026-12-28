from task_2 import CNN as task_2
from core import data_prep
from core import model
from core.visualize.task_3 import write_one_example_per_image

from core.visualize import *

import keras
import tensorflow as tf

seed = 7  # Teamnr.


def main():
    # at the start of every run
    keras.utils.set_random_seed(seed)
    tf.config.experimental.enable_op_determinism()

    # task 2
    task_2.MNIST(seed)

    # task 3
    data_bundle = data_prep.cifar_load(seed)

    # task 4
    # cnn = model.create_cnn(seed, data_bundle)

    # task 5
    # task 6
    # task 7
    # task 8
    # task 9
    # task 10

    visualize = True
    if visualize:
        # visualize some stuff
        print("Dummy visualize")
        write_one_example_per_image(data_bundle)


if __name__ == "__main__":
    main()
