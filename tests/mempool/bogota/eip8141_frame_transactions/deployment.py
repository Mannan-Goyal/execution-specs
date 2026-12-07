"""
Counterfactual account deployment helpers for the EIP-8141 mempool tests.

An account's address is the `CREATE2` address of a factory, a salt and
initcode that embeds the owner's verifier and key, so the address commits to
the owner. Its first frame transaction proves the owner's claim in a proof
frame, deploys the wallet with a `deploy` frame calling the factory, then the
wallet approves in a `VERIFY` frame when the claim holds.
"""

from typing import Optional

from execution_testing import (
    Address,
    Bytecode,
    Bytes,
    Frame,
    FrameFlag,
    Hash,
    Initcode,
    Op,
    compute_create2_address,
)

from tests.bogota.eip8141_frame_transactions.spec import Spec
from tests.bogota.eip8141_frame_transactions.test_proof_accounts import (
    Owner,
    claim_holds,
)

SALT = Hash(0)
"""Salt the factory deploys every wallet with."""

SENDER_BALANCE = 10**18
"""Balance of a funded sender, far above any transaction's cost."""

FACTORY_CODE = (
    Op.CALLDATACOPY(0, 32, Op.SUB(Op.CALLDATASIZE, 32))
    + Op.POP(Op.CREATE2(0, 0, Op.SUB(Op.CALLDATASIZE, 32), Op.CALLDATALOAD(0)))
    + Op.STOP
)
"""
Factory that deploys the initcode following a 32-byte salt in its calldata
with `CREATE2`, whoever calls it.
"""

DEPLOY_GAS = 50_000
DEPLOY_STATE_GAS = 400_000
VERIFY_GAS = 10_000
"""
Frame budgets within the public mempool caps, with room for every wallet
and constructor the tests deploy, and for the proof frames of an owner and
a payer next to them.
"""


def approving_code(
    check: Bytecode,
    scope: FrameFlag = Spec.APPROVE_EXECUTION_AND_PAYMENT,
) -> Bytecode:
    """
    Return code that approves `scope` when `check` leaves a non-zero word,
    and reverts otherwise.
    """
    approve = Op.APPROVE(0, 0, scope)
    rejected = check + Op.ISZERO
    destination = len(rejected) + len(Op.PUSH2[0]) + 1 + len(approve)
    code = rejected + Op.PUSH2[destination] + Op.JUMPI + approve
    assert len(code) == destination
    return code + Op.JUMPDEST + Op.REVERT(0, 0)


def wallet(
    owner: Owner,
    scope: FrameFlag = Spec.APPROVE_EXECUTION_AND_PAYMENT,
) -> Bytecode:
    """
    Return wallet code approving `scope` when the transaction proves the
    owner's claim over the canonical signature hash.
    """
    return approving_code(
        claim_holds(owner, Op.TXPARAM(Spec.TXPARAM_SIG_HASH)), scope
    )


def deployment_data(initcode: Bytecode, salt: Hash = SALT) -> Bytes:
    """Return the factory calldata deploying `initcode`."""
    return Bytes(bytes(salt) + bytes(initcode))


def account_address(factory: Address, initcode: Bytecode) -> Address:
    """Return the address the factory deploys `initcode` at."""
    return compute_create2_address(factory, SALT, initcode)


def wallet_initcode(
    wallet_code: Bytecode, constructor: Optional[Bytecode] = None
) -> Initcode:
    """Return initcode running `constructor` and deploying the wallet."""
    return Initcode(deploy_code=wallet_code, initcode_prefix=constructor)


def deploy_frame(factory: Address, data: Bytes, **overrides: object) -> Frame:
    """Return a `deploy` frame calling `factory` with `data`."""
    overrides.setdefault("gas_limit", DEPLOY_GAS)
    overrides.setdefault("state_gas_limit", DEPLOY_STATE_GAS)
    return Frame.default(target=factory, data=data, **overrides)


def self_verify_frame(**overrides: object) -> Frame:
    """Return a `VERIFY` frame running the sender's code."""
    overrides.setdefault("gas_limit", VERIFY_GAS)
    overrides.setdefault("state_gas_limit", 0)
    return Frame.verify(**overrides)
