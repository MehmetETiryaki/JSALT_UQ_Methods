from uq_methods import auq_functionals, dlexsim, ptrue_uncertainty

# 3 answers to the same question, checking how different the words are
answers = ["Paris is the capital", "Paris is the capital", "Lyon is the capital"]
print("dlexsim", dlexsim(answers, metric="jaccard"))

# Asked the model if its answer is correct, P(yes) = 0.8
print("ptrue  ", ptrue_uncertainty(0.8))

# Confidences the agent gave at each step
print("auq    ", auq_functionals([0.9, 0.5, 0.7]))
