# ReLU

An **activation function** transforms the values produced by a neural network layer before they reach the next layer. The rectified linear unit, or **ReLU**, keeps positive values and sets negative values to zero.

## Why a network needs a nonlinear function

A layer that multiplies an input by a weight and adds a bias produces a straight line. Applying another such layer still gives a straight line. For example, doubling a value, adding one and then tripling the result gives

$$
3(2x+1)=6x+3
$$

A single layer could produce the same result. In a network with many inputs and outputs, the same principle applies to a sequence of matrix multiplications and bias additions.

ReLU introduces a bend at zero. Its graph is flat for negative inputs and rises with a slope of one for positive inputs. Placing that bend between layers lets the network learn relationships that a single straight line cannot represent.

## What happens to each element

| Input | ReLU output |
|---|---|
| −3 | 0 |
| 0 | 0 |
| 0.5 | 0.5 |
| 4 | 4 |

A negative input still has a position in the output vector. Its value becomes zero, and the positions of all other elements stay the same.

## Different input signs within a warp

A **warp** is a group of 32 GPU threads. Neighboring threads in a warp can read values with different signs. One thread might need to preserve a positive number while the next produces zero.

If threads in the same warp take different branches, the GPU may need to execute each path with only part of the warp active. This is called **warp divergence**.

Different results alone do not imply divergence. For a simple operation like ReLU, the compiler can sometimes select a result for each thread without taking separate branches. Each thread still needs only its own input value.