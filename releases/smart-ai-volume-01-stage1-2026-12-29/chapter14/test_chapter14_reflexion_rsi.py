from chapter14_reflexion_rsi import attempt, reflexion_loop
assert attempt([]) == (420, False)
assert attempt(["check units first"]) == (42, True)
assert reflexion_loop() == 42
print("1 test passed")
