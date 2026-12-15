import os

import tensorflow.compat.v1 as tf

tf.disable_v2_behavior()

from absl import app

from cgan import CGAN

flags = tf.app.flags

flags.DEFINE_integer("epochs",        100,      "epochs per training step")
flags.DEFINE_float("learning_rate",   0.0001,   "learning rate for the model")
flags.DEFINE_integer("image_size",    128,      "input image size in pixels")
flags.DEFINE_bool("training",         True,     "run training")
flags.DEFINE_string("checkpoint_dir", "checkpoint", "where to save the model")
flags.DEFINE_integer("iterations",    100000,   "number of patches")
flags.DEFINE_integer("batch_size",    64,       "batch size")
flags.DEFINE_float("beta1",           0.5,      "Adam beta1")
flags.DEFINE_float("beta2",           0.9,      "Adam beta2")
flags.DEFINE_integer("z_dim",         128,      "noise vector dimension")
FLAGS = flags.FLAGS


def _main(argv):
    print("Initializing params")
    for d in (FLAGS.checkpoint_dir, "new_data", "fake_art"):
        os.makedirs(d, exist_ok=True)
    cgan = CGAN(FLAGS)
    cgan.train()


if __name__ == '__main__':
    app.run(_main)
