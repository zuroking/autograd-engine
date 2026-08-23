# 🚀 Autograd Engine: Explain Like I'm 5 (ELI5)

*[⬅ Back to main README](README.md)* | *[🇷🇺 Русская версия](ELI5_ru.md)*

Everyone says that neural networks "learn from their mistakes." But how exactly does a piece of code know *what* it did wrong? The `autograd-engine` project is the exact hidden mechanism that allows a neural network to understand its errors and fix them!

## 🍳 The Forward and Backward Pass (Cooking Soup)
Imagine you're cooking soup following a long recipe (this is called the **Forward pass**).
At the end, you taste the soup and realize: "Yuck, too salty!" (this is the **Loss function**, it measures the error).

Now you need to find out whose fault it is. You start unwinding the recipe backward:
* "Well, at the very end I added dill — not its fault."
* "Before that I added water — not it either."
* "Aha! In step two, I added three spoons of salt instead of one!"

This "rewinding time" and calculating the blame of each ingredient is called **Backpropagation** (or the *Backward pass*). The engine does this automatically using complex calculus (derivatives).

## 📦 Tensors and the stretching magic (Broadcasting)
Instead of regular numbers, neural networks work with giant grids of numbers called **Tensors**. 
Imagine you have a box of 100 cupcakes, and you want to put one cherry on each. Instead of writing the command "add cherry" 100 times, you just say "+1 cherry", and the engine uses the magic of **Broadcasting** — it automatically "stretches" your command to apply to all the cupcakes at once. In this project, this magic works perfectly even when rewinding time backward!

## 🏋️ The Coach (SGD Optimizer)
Once the engine finds the mistake ("too much salt"), the **Coach** steps in (an Optimizer, like SGD). It tells the chef (the neural network): "Next time you cook this soup, use 2 fewer spoons of salt." This way, step by step, the neural network learns and gets smarter.

## 🛠️ Why is this pro-level?
Most programmers just use ready-made "kitchens" built by giant corporations (like PyTorch by Meta or TensorFlow by Google), where all of this happens under the hood.
* **Built from scratch:** In this project, the entire time-rewinding and error-calculating mechanism is written from absolute scratch using pure math (the NumPy library).
* **The hidden traps:** The Broadcasting magic during the backward rewind is where 90% of beginners fail. Here, a perfect custom algorithm (`reduce_grad_to_shape`) was written to handle it flawlessly.
* **Strict verification:** To prove the math works perfectly, every single operation passes a `gradcheck` — the code tests its calculations as rigorously as a physics teacher checking formulas down to the thousandths of a decimal.

---
*💡 Want to see the math, computation graphs, and strict architectural rules? Check out [CLAUDE_PROMPT.md](CLAUDE_PROMPT.md).*
