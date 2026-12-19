"""Build-time patch for rlkit/torch/sac/sac.py (torch >= 1.5).

The policy loss depends on qf1/qf2, whose parameters are updated in place by the Q-function
optimizer steps before policy_loss.backward() is called; torch 1.1 allowed this, torch >= 1.5
raises "one of the variables needed for gradient computation has been modified by an inplace
operation". As in upstream rlkit (vitchyr/rlkit, 2020), the policy update is moved before
the Q-function updates. Usage: python patch_sac.py <path to sac.py>
"""
import sys

QF = """        self.qf1_optimizer.zero_grad()
        qf1_loss.backward()
        self.qf1_optimizer.step()

        self.qf2_optimizer.zero_grad()
        qf2_loss.backward()
        self.qf2_optimizer.step()

"""
POLICY = """        self.policy_optimizer.zero_grad()
        policy_loss.backward()
        self.policy_optimizer.step()
"""

path = sys.argv[1]
with open(path) as f:
    src = f.read()
old = QF + POLICY
if src.count(old) != 1:
    sys.exit('patch_sac: expected update block not found in ' + path)
with open(path, 'w') as f:
    f.write(src.replace(old, POLICY + '\n' + QF.rstrip('\n') + '\n'))
print('patch_sac: policy update moved before the Q updates')
