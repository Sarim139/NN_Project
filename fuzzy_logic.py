import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl

confidence = ctrl.Antecedent(np.arange(0, 101, 1), 'confidence')
sharpness = ctrl.Antecedent(np.arange(0, 101, 1), 'sharpness')

decision = ctrl.Consequent(np.arange(0, 101, 1), 'decision')

# Membership functions for confidence
confidence['low'] = fuzz.trimf(confidence.universe, [0, 0, 50])
confidence['medium'] = fuzz.trimf(confidence.universe, [30, 50, 70])
confidence['high'] = fuzz.trimf(confidence.universe, [60, 100, 100])

# Membership functions for sharpness
sharpness['blurred'] = fuzz.trimf(sharpness.universe, [0, 0, 40])
sharpness['normal'] = fuzz.trimf(sharpness.universe, [30, 50, 70])
sharpness['sharp'] = fuzz.trimf(sharpness.universe, [60, 100, 100])

# Membership functions for output
decision['real'] = fuzz.trimf(decision.universe, [0, 0, 50])
decision['uncertain'] = fuzz.trimf(decision.universe, [30, 50, 70])
decision['fake'] = fuzz.trimf(decision.universe, [60, 100, 100])

# Rules
rule1 = ctrl.Rule(confidence['high'] & sharpness['sharp'], decision['fake'])

rule2 = ctrl.Rule(confidence['medium'], decision['uncertain'])

rule3 = ctrl.Rule(confidence['low'], decision['real'])

rule4 = ctrl.Rule(confidence['high'] & sharpness['blurred'], decision['uncertain'])

rule5 = ctrl.Rule(confidence['medium'] & sharpness['sharp'], decision['fake'])

system = ctrl.ControlSystem([
    rule1,
    rule2,
    rule3,
    rule4,
    rule5
])

def fuzzy_decision(conf, sharp):

    simulator = ctrl.ControlSystemSimulation(system)

    simulator.input['confidence'] = conf
    simulator.input['sharpness'] = sharp

    simulator.compute()

    if 'decision' not in simulator.output:
        return 50

    return simulator.output['decision']