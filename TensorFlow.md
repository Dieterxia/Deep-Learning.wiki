[[_TOC_]]

# 1. 构建图
Tensorflow 1.x构建静态图

## 1.1 TensorFlow基础方法

## 1.2 Tensor
* tf.constant初始化常量
* tf.Variable来初始化变量tensor，通过不同的tf方法计算，构建图(graph)。 （详情[https://wiki.jikexueyuan.com/project/tensorflow-zh/how_tos/variables/index.html](https://wiki.jikexueyuan.com/project/tensorflow-zh/how_tos/variables/index.html)）
* tf.placeholder相当于定义了一个位置，在这个位置上的数据在程序运行时再指定。不会为计算图增加节点。

## 1.3 执行
* 在会话 (Session) 的上下文 (context) 中执行图.
* 

# 2. Eager
Tensorflow 2.x默认动态图

## 2.1 Eager Execution
* 参照[https://www.tensorflow.org/guide/eager](https://www.tensorflow.org/guide/eager)
* 该环境可立即评估操作，而无需构建图 适合调试
* Tensorflow2.0中，默认情况下启用急切执行。动态图tf.config.experimental_run_functions_eagerly(True) 可用tf.executing_eagerly()询问当前环境

## 2.2 Eager Tensor
* Tensorflow 2.0默认动态图的情况下可用tf.function修饰方法转换为静态图集成双方优点
* tf.tensor在静态图，EagerTensor在动态图
* EagerTensor.numpy()可之间转换为numpy.array
* 使用tf.numpy_function
* 参照[https://zhuanlan.zhihu.com/p/74441082](https://zhuanlan.zhihu.com/p/74441082)


