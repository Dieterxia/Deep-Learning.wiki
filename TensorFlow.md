[[_TOC_]]

# 1. 构建图
Tensorflow 1.x构建静态图

## 1.1 TensorFlow基础函数
* tf.less(x,y,name=None) 检测tensor x<y? 返回值是一个bool型的tensor
* tf.logical_and(x, y, name=None) 返回 x AND y
* tf.cond(pred, fn1, fn2, name=None): result = tf.cond(x < y, lambda: tf.add(x, z), lambda: tf.square(y)) → x<y:则返回x+z, 反之y^2。 但涉及到的比如z的算法不管哪种情况都会被执行。
* b = tf.cast(A, tf.float32)改数据类型为float32
* tf.map_fn(fn, elems, dtype=None…) elems执行fn，如果fn返回类型不与elems相同需要指定dtype，遍历输入的第一个维度，对每一个batch执行fn。
* tf.py_func(func, inp, Tout, stateful=True, name=None)
  * 包装普通的 Python 函数，这个函数接受 numpy 的数组作为输入和输出，让这个函数可以作为 TensorFlow 计算图上的计算节点 OP 来使用。
  * func: 一个 Python 函数, 它接受 NumPy 数组作为输入和输出，并且数组的类型和大小必须和输入和输出用来衔接的 Tensor 大小和数据类型相匹配.
  * inp: 输入的 Tensor 列表. 
  * Tout: 输出 Tensor 数据类型的列表或元祖. 可以结束后加一行 .set_shape(原shape)
  * stateful: 状态，布尔值.
  * name: 节点 OP 的名称.
  * 关于stateful： operation分为有状态的与无状态的operation，无状态的operation主要进行数学计算，比如矩阵乘法，加法等，如果给该OP同一个输入，那么将会得到同一个输出；有状态的operation(stateful operation) 分为variable以及queue，variable负责保存机器学习模型的模型参数，queue提供更加复杂的模型架构，给定同一个输入，可能会得到不同的输出。
* [tf.py_function](https://www.tensorflow.org/api_docs/python/tf/py_function)是py_func升级版可以使用GPU
  * Wraps a python function into a TensorFlow op that executes it eagerly. 
  * not be serialized in a GraphDef。
* tf.nn.l2_normalize(x, dim, epsilon=1e-12, name=None)输出：output = x /sqrt(max(sum(x**2), epsilon))
* tf.gather_nd(x, [1, 2])获得第1行第二列元素，可以扩展为tf.gather_nd(x, [[1, 2], [4, 3], [2, 5]]), 而tf.gather_nd(x, [[1], [3]])获得第1行和第3行元素
* 矩阵相乘
  * tf.multiply(x, y, name=None)  →return x * y element-wise
  * tf.matmul(a, b, transpose_a=False, transpose_b=False, adjoint_a=False, adjoint_b=False, a_is_sparse=False, b_is_sparse=False, name=None) →左行右列
* [Colletion](https://blog.csdn.net/u011851421/article/details/83011282)将tensor变量集合一起
* [Slim](https://blog.csdn.net/mao_xiao_feng/article/details/73409975)
  * tensorflow.contrib.slim 代码瘦身
  * slim.utils.convert_collection_to_dict: 作用和tf.get_collection类似，主要就是获得一个collection里的所有tensor, 但以字典的形式返回

## 1.2 Tensor
[Tensor类型](https://blog.csdn.net/Fly2Leo/article/details/78539950)
* tf.constant()初始化常量
* tf.Variable()或者tf.get_variable()来初始化变量tensor，通过不同的tf方法计算，构建图(graph)。 （详情[https://wiki.jikexueyuan.com/project/tensorflow-zh/how_tos/variables/index.html](https://wiki.jikexueyuan.com/project/tensorflow-zh/how_tos/variables/index.html)）
* tf.placeholder相当于定义了一个位置，在这个位置上的数据在程序运行时再指定。不会为计算图增加节点。
 ```python
 import tensorflow as tf
 
 #定义placeholder
 a = tf.placeholder(tf.float32, shape(2), name='a')
 b = tf.placeholder(tf.float32, shape(2), name='b')
 
 #定义加法运算
 output = tf.add(a, b)
 
 #通过session执行加法运算
 with tf.Session() as sess:
    # 执行时传入placeholder值
    print(sess.run(output, feed_dict={a:[7.0, 1.0], b:[2.0, 3.0]}))
    
 输出 [9., 4.]
 ```
* 命名域tf.variable_scope可以让变量有相同的命名，包括tf.get_variable得到的变量，还有tf.Variable的变量。tf.name_scope可以让变量有相同的命名，只是限于tf.Variable的变量。
 ```python
 import tensorflow as tf;  
 import numpy as np;  
 import matplotlib.pyplot as plt;  
 
 with tf.name_scope('V1'):
    # a1 = tf.get_variable(name='a1', shape=[1], initializer=tf.constant_initializer(1))
    a2 = tf.Variable(tf.random_normal(shape=[2,3], mean=0, stddev=1), name='a2')
 with tf.name_scope('V2'):
    # a3 = tf.get_variable(name='a1', shape=[1], initializer=tf.constant_initializer(1))
    a4 = tf.Variable(tf.random_normal(shape=[2,3], mean=0, stddev=1), name='a2')
  
 with tf.Session() as sess:
    sess.run(tf.initialize_all_variables())
    # print a1.name
    print a2.name
    # print a3.name
    print a4.name

 V1/a2:0
 V2/a2:0
 ```
* [样本迭代器](https://blog.csdn.net/Strive_For_Future/article/details/92586649) 可以用tf.data.Dataset.from_tensor_slices(tensor)将整个tensor数据集沿第一维度切片和tf.data.Dataset.from_generator()通过一个生成器遍历数据集

## 1.3 执行图
* [https://wiki.jikexueyuan.com/project/tensorflow-zh/get_started/basic_usage.html](https://wiki.jikexueyuan.com/project/tensorflow-zh/get_started/basic_usage.html)
* 使用图 (graph) 来表示计算任务.
* 在会话 (Session) 的上下文 (context) 中执行图。
* 使用 feed 和 fetch 可以为任意的操作(arbitrary operation) 赋值或者从其中获取数据.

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

# 3. TensorBoard
TensorBoard使数据之类可以实时可视化。

## 3.1 TensorBoard构建代码
* TensorBoard构建流程[\[1\]](#refer-anchor-1)
  1. 添加（数据， 损失函数，指标metric...）曲线，（输入，输出，特征图...）图片，（参数weights, 梯度）直方图节点：tf.summary.scalar/image/histogram()等
  2. 汇总记录节点：merged = tf.summary.merge_all()
  3. 运行汇总节点：summary = sess.run(merged)，得到汇总结果
  4. 日志书写器实例化：summary_writer = tf.summary.FileWriter(logdir, graph=sess.graph)，实例化的同时传入 graph 将当前计算图写入日志
  5. 调用日志书写器实例对象summary_writer的add_summary(summary, global_step=i)方法将所有汇总日志写入文件
  6. 调用日志书写器实例对象summary_writer的close()方法写入内存，否则它每隔120s写入一次
* TensorBoard会显示计算图，通过tf.name_scope()或者tf.variable_scope()来给共同功能的节点共同的命名空间。

## 3.2 Tensorflow命令行激活
* 命令行开启
  * tensorboard --logdir <path>
  * 或者 tensorboard --logdir . 加载所有日志文件
  * 或者 tensorboard --logdir=1:<path1>,2:<path2>… 加载多个
  * tensorboard --logdir=<path> --port=6005 默认port为6006，可以改
  * 打开浏览器 http://localhost:6005/ 可以看到可视化数据
* 远程操作
  * 只能 python3 -m tensorboard.main --logdir=\<path>
  * [执行操作使服务器port转发至本地](https://zhuanlan.zhihu.com/p/31457591)
  * 或者直接输入网址到http://129.187.227.151:6006/
* [port被占用](https://blog.csdn.net/weixin_38502181/article/details/85122444)
  * lsof -i:6006查看pid
  * kill -9 pid-数

# 文献引用
<div id="refer-anchor-1"></div>

* [1] [TensorBoard构建](https://blog.csdn.net/gsww404/article/details/78605784)
