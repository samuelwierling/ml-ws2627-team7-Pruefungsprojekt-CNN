from core.visualize import task_3
from task_2 import CNN as task_2
from core import data_prep
from core import model
from core.visualize import task_5
from core.visualize import task_6
# from core.visualize.task_3 import write_one_example_per_image

from core.visualize import task_3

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

    # task 5
    cnn_spec = model.models["cnn_01"]
    cnn, history = model.create_cnn(seed, data_bundle, cnn_spec)

    # task 6
    for spec in model.tuning_models:
        model.create_cnn(seed, data_bundle, spec)

    # task 7
    # task 8
    # task 9
    # task 10

    visualize = True
    if visualize:
        # visualize some stuff
        print("Dummy visualize")
        task_3.write_one_example_per_image(data_bundle)
        task_3.write_class_distribution(data_bundle)
        task_5.write_curves(cnn_spec.history_path)
        task_6.write_results(seed)
        task_6.write_curves()


if __name__ == "__main__":
    main()
