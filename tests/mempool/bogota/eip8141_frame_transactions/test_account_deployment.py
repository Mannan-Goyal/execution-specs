"""
Counterfactual account deployment tests for the public mempool rules of
[EIP-8141: Frame Transaction](https://eips.ethereum.org/EIPS/eip-8141).

A funded address with no code sends its first frame transaction as
`[proof, deploy, self_verify, user_op]`: the `proof` frame proves the
owner's claim over the canonical signature hash, the `deploy` frame has a
factory `CREATE2` the wallet at `tx.sender`, then the wallet approves when
the transaction proves that claim. Inside the first `deploy` frame the
mempool allows installing code at `tx.sender` and writing its storage, but
no other state write.
"""

from typing import List

import pytest
from execution_testing import (
    Alloc,
    Bytecode,
    Frame,
    MempoolTestFiller,
    Op,
    Transaction,
    TransactionException,
)

from tests.bogota.eip8141_frame_transactions.spec import Spec
from tests.bogota.eip8141_frame_transactions.test_proof_accounts import (
    CONTRACT_VERIFIER_CODE,
    Owner,
    claim_holds,
    make_owner,
)

from .deployment import (
    FACTORY_CODE,
    SENDER_BALANCE,
    VERIFY_GAS,
    account_address,
    approving_code,
    deploy_frame,
    deployment_data,
    self_verify_frame,
    wallet,
    wallet_initcode,
)
from .spec import MempoolRule, MempoolSpec, ref_spec_8141

REFERENCE_SPEC_GIT_PATH = ref_spec_8141.git_path
REFERENCE_SPEC_VERSION = ref_spec_8141.version

pytestmark = pytest.mark.valid_from("Bogota")

with_all_schemes = pytest.mark.parametrize(
    "scheme", ["contract", "secp256k1", "p256"]
)
"""
Owners proving with a contract verifier, or with the secp256k1 or P-256
protocol verifier. leanSPHINCS is left out to keep one owner per scheme
the tests covered before proof frames.
"""

OWNER_SLOT = 0x00
"""Slot of the wallet's storage that a constructor writes the owner to."""

DEPLOY_RULES = [MempoolRule.PREFIX_SHAPE, MempoolRule.DEPLOY_INSTALLS_CODE]


def user_op(pre: Alloc) -> Frame:
    """Return a `SENDER` frame calling a fresh contract."""
    return Frame.sender(target=pre.deploy_contract(code=Op.STOP))


def deploying_transaction(
    pre: Alloc,
    owner: Owner,
    *,
    wallet_code: Bytecode | None = None,
    constructor: Bytecode | None = None,
    factory_code: Bytecode = FACTORY_CODE,
    deploy_overrides: dict | None = None,
    error: TransactionException | None = None,
) -> tuple:
    """
    Return the funded counterfactual sender and its first transaction,
    `[proof, deploy, self_verify, user_op]`, deploying the owner's wallet.
    """
    if wallet_code is None:
        wallet_code = wallet(owner)
    initcode = wallet_initcode(wallet_code, constructor)
    factory = pre.deploy_contract(code=factory_code)
    sender = account_address(factory, initcode)
    pre.fund_address(sender, SENDER_BALANCE)
    tx = Transaction(
        sender=sender,
        frames=[
            owner.proof(),
            deploy_frame(
                factory,
                deployment_data(initcode),
                **(deploy_overrides or {}),
            ),
            self_verify_frame(),
            user_op(pre),
        ],
        error=error,
    )
    return sender, tx


@with_all_schemes
def test_deploy_and_self_verify(
    mempool_test: MempoolTestFiller, pre: Alloc, scheme: str
) -> None:
    """
    Admit an account's first transaction, which deploys its wallet with
    a factory and has the wallet approve on the owner's claim.
    """
    _, tx = deploying_transaction(pre, make_owner(scheme, pre, 1))

    mempool_test(
        pre=pre,
        tx=tx,
        broadcast=True,
        rules=DEPLOY_RULES + [MempoolRule.STATE_WRITE],
    )


@with_all_schemes
def test_deploy_with_paymaster(
    mempool_test: MempoolTestFiller, pre: Alloc, scheme: str
) -> None:
    """
    Admit `[proof, proof, deploy, only_verify, pay]` from a sender that
    does not exist, with a default-code payer approving the payment on its
    own proof frame.
    """
    owner = make_owner(scheme, pre, 1)
    initcode = wallet_initcode(wallet(owner, Spec.APPROVE_EXECUTION))
    factory = pre.deploy_contract(code=FACTORY_CODE)
    sender = account_address(factory, initcode)
    payer = pre.fund_eoa()

    tx = Transaction(
        sender=sender,
        frames=[
            owner.proof(),
            Frame.proof(payer),
            deploy_frame(factory, deployment_data(initcode)),
            self_verify_frame(flags=Spec.APPROVE_EXECUTION),
            self_verify_frame(flags=Spec.APPROVE_PAYMENT, target=payer),
            user_op(pre),
        ],
    )

    mempool_test(
        pre=pre,
        tx=tx,
        broadcast=True,
        rules=DEPLOY_RULES,
    )


@with_all_schemes
def test_constructor_writes_sender_storage(
    mempool_test: MempoolTestFiller, pre: Alloc, scheme: str
) -> None:
    """
    Admit a deployment whose constructor stores the owner in the wallet's
    storage, which the wallet then reads as the key of the claim it tests.
    """
    owner = make_owner(scheme, pre, 1)
    _, tx = deploying_transaction(
        pre,
        owner,
        wallet_code=approving_code(
            Op.HASCLAIM(
                owner.verifier,
                Op.SLOAD(OWNER_SLOT),
                Op.TXPARAM(Spec.TXPARAM_SIG_HASH),
            )
        ),
        constructor=Op.SSTORE(OWNER_SLOT, owner.key),
    )

    mempool_test(
        pre=pre,
        tx=tx,
        broadcast=True,
        rules=DEPLOY_RULES
        + [MempoolRule.STATE_WRITE, MempoolRule.STORAGE_OUTSIDE_SENDER],
    )


@with_all_schemes
def test_proxy_wallet(
    mempool_test: MempoolTestFiller, pre: Alloc, scheme: str
) -> None:
    """
    Admit a deployment of a proxy whose implementation, reached with
    `DELEGATECALL`, checks the owner the constructor stored in the
    sender's storage.
    """
    owner = make_owner(scheme, pre, 1)
    implementation = pre.deploy_contract(
        code=Op.MSTORE(
            0,
            Op.HASCLAIM(
                owner.verifier,
                Op.SLOAD(OWNER_SLOT),
                Op.TXPARAM(Spec.TXPARAM_SIG_HASH),
            ),
        )
        + Op.RETURN(0, 32)
    )
    proxy = approving_code(
        Op.POP(Op.DELEGATECALL(Op.GAS, implementation, 0, 0, 0, 32))
        + Op.MLOAD(0)
    )
    _, tx = deploying_transaction(
        pre,
        owner,
        wallet_code=proxy,
        constructor=Op.SSTORE(OWNER_SLOT, owner.key),
    )

    mempool_test(
        pre=pre,
        tx=tx,
        broadcast=True,
        rules=DEPLOY_RULES + [MempoolRule.STORAGE_OUTSIDE_SENDER],
    )


@with_all_schemes
@pytest.mark.parametrize("over", [False, True], ids=["at_cap", "over_cap"])
@pytest.mark.parametrize("dimension", ["execution", "state"])
def test_validation_gas_caps(
    mempool_test: MempoolTestFiller,
    pre: Alloc,
    scheme: str,
    dimension: str,
    over: bool,
) -> None:
    """
    Admit a deployment whose prefix budgets reach a public mempool gas
    cap exactly, and refuse it one gas over.

    The execution cap counts the execution limits of every prefix frame,
    the owner's proof frame included, so it depends on the verifier.
    """
    owner = make_owner(scheme, pre, 1)
    excess = 1 if over else 0
    if dimension == "execution":
        budget = {
            "gas_limit": MempoolSpec.MAX_VERIFY_GAS
            - owner.proof().gas_limit
            - VERIFY_GAS
            + excess
        }
        rule = MempoolRule.VERIFY_GAS
    elif dimension == "state":
        # The proof and `self_verify` frames have no state budget.
        budget = {"state_gas_limit": MempoolSpec.MAX_VERIFY_STATE_GAS + excess}
        rule = MempoolRule.VERIFY_STATE_GAS
    else:
        raise ValueError(f"unknown dimension: {dimension}")
    _, tx = deploying_transaction(pre, owner, deploy_overrides=budget)

    mempool_test(
        pre=pre,
        tx=tx,
        broadcast=not over,
        rules=[rule],
    )


@with_all_schemes
def test_wallet_already_deployed(
    mempool_test: MempoolTestFiller, pre: Alloc, scheme: str
) -> None:
    """
    Admit `[proof, self_verify, user_op]` from a wallet that already exists,
    without a `deploy` frame.
    """
    owner = make_owner(scheme, pre, 1)
    sender = pre.deploy_contract(code=wallet(owner), balance=SENDER_BALANCE)

    tx = Transaction(
        sender=sender,
        nonce=1,
        frames=[owner.proof(), self_verify_frame(), user_op(pre)],
    )

    mempool_test(
        pre=pre,
        tx=tx,
        broadcast=True,
        rules=[MempoolRule.PREFIX_SHAPE],
    )


@pytest.mark.parametrize(
    "nonce,error,rules",
    [
        pytest.param(
            1,
            None,
            # The colliding `CREATE2` installs no code, and the factory's
            # nonce bump is then a write outside the sender.
            [MempoolRule.DEPLOY_INSTALLS_CODE, MempoolRule.STATE_WRITE],
            id="resigned",
        ),
        pytest.param(
            0,
            TransactionException.NONCE_MISMATCH_TOO_LOW,
            [MempoolRule.DEPLOY_INSTALLS_CODE],
            id="stale",
        ),
    ],
)
@with_all_schemes
# The wallet sits at the address the factory deploys it at.
@pytest.mark.pre_alloc_mutable
def test_deploy_front_run(
    mempool_test: MempoolTestFiller,
    pre: Alloc,
    scheme: str,
    nonce: int,
    error: TransactionException | None,
    rules: List[str],
) -> None:
    """
    Refuse a deploying transaction after a third party deployed the
    wallet first.

    Signed again for the nonce the deployment left, the transaction is
    valid, since the wallet still approves, but its `deploy` frame no
    longer installs code. Signed for the old nonce, it is invalid.
    """
    owner = make_owner(scheme, pre, 1)
    wallet_code = wallet(owner)
    initcode = wallet_initcode(wallet_code)
    factory = pre.deploy_contract(code=FACTORY_CODE)
    sender = pre.deploy_contract(
        code=wallet_code,
        balance=SENDER_BALANCE,
        address=account_address(factory, initcode),
    )

    tx = Transaction(
        sender=sender,
        nonce=nonce,
        frames=[
            owner.proof(),
            deploy_frame(factory, deployment_data(initcode)),
            self_verify_frame(),
            user_op(pre),
        ],
        error=error,
    )

    mempool_test(
        pre=pre,
        tx=tx,
        broadcast=False,
        rules=rules,
    )


@pytest.mark.parametrize(
    "deploy_target,rules",
    [
        pytest.param(
            Op.STOP,
            [MempoolRule.DEPLOY_INSTALLS_CODE],
            id="installs_nothing",
        ),
        pytest.param(
            FACTORY_CODE,
            [MempoolRule.DEPLOY_INSTALLS_CODE, MempoolRule.STATE_WRITE],
            id="installs_elsewhere",
        ),
        pytest.param(
            Op.REVERT(0, 0),
            [MempoolRule.DEPLOY_INSTALLS_CODE, MempoolRule.PREFIX_REVERT],
            id="reverts",
        ),
    ],
)
def test_deploy_frame_without_code_at_sender(
    mempool_test: MempoolTestFiller,
    pre: Alloc,
    deploy_target: Bytecode,
    rules: List[str],
) -> None:
    """
    Refuse a transaction whose `deploy` frame leaves `tx.sender` without
    code.

    The sender is a secp256k1 address whose default code approves on the
    claim of the proof frame the transaction leads with, so the transaction
    stays valid whatever the `deploy` frame does.
    """
    sender = pre.fund_eoa(amount=SENDER_BALANCE)
    target = pre.deploy_contract(code=deploy_target)

    tx = Transaction(
        sender=sender,
        frames=[
            deploy_frame(target, deployment_data(wallet_initcode(Op.STOP))),
            self_verify_frame(),
            user_op(pre),
        ],
    )

    mempool_test(
        pre=pre,
        tx=tx,
        broadcast=False,
        rules=rules,
    )


@pytest.mark.parametrize(
    "factory_code,rules",
    [
        pytest.param(
            Op.SSTORE(0, 1) + FACTORY_CODE,
            # An `SSTORE` outside `tx.sender`'s storage is also banned.
            [MempoolRule.STATE_WRITE, MempoolRule.BANNED_OPCODE],
            id="writes_own_storage",
        ),
        pytest.param(
            Op.POP(Op.SLOAD(0)) + FACTORY_CODE,
            [MempoolRule.STORAGE_OUTSIDE_SENDER],
            id="reads_own_storage",
        ),
    ],
)
@with_all_schemes
def test_factory_storage_access(
    mempool_test: MempoolTestFiller,
    pre: Alloc,
    scheme: str,
    factory_code: Bytecode,
    rules: List[str],
) -> None:
    """
    Refuse a deployment whose factory writes or reads its own storage,
    such as a registry of deployments or a configurable implementation.
    """
    _, tx = deploying_transaction(
        pre, make_owner(scheme, pre, 1), factory_code=factory_code
    )

    mempool_test(
        pre=pre,
        tx=tx,
        broadcast=False,
        rules=rules,
    )


@pytest.mark.parametrize(
    "constructor,rule",
    [
        pytest.param(
            Op.POP(Op.CREATE(0, 0, 0)),
            MempoolRule.STATE_WRITE,
            id="creates_contract",
        ),
        pytest.param(
            Op.POP(Op.TIMESTAMP),
            MempoolRule.BANNED_OPCODE,
            id="TIMESTAMP",
        ),
        pytest.param(
            Op.POP(Op.NUMBER),
            MempoolRule.BANNED_OPCODE,
            id="NUMBER",
        ),
        pytest.param(
            Op.POP(Op.BALANCE(Op.CALLER)),
            MempoolRule.BANNED_OPCODE,
            id="BALANCE",
        ),
    ],
)
@with_all_schemes
def test_constructor_violation(
    mempool_test: MempoolTestFiller,
    pre: Alloc,
    scheme: str,
    constructor: Bytecode,
    rule: str,
) -> None:
    """
    Refuse a deployment whose constructor creates a second contract or
    runs a banned opcode, since the `deploy` frame is part of the
    validation prefix.
    """
    _, tx = deploying_transaction(
        pre, make_owner(scheme, pre, 1), constructor=constructor
    )

    mempool_test(
        pre=pre,
        tx=tx,
        broadcast=False,
        rules=[rule],
    )


@with_all_schemes
def test_initcode_reverts(
    mempool_test: MempoolTestFiller, pre: Alloc, scheme: str
) -> None:
    """
    Refuse a deployment whose initcode reverts: the `VERIFY` frame then
    runs the default code of a sender with no code, which finds no
    `SECP256K1_VERIFIER` claim keyed by the sender's address, so the
    transaction is invalid.
    """
    _, tx = deploying_transaction(
        pre,
        make_owner(scheme, pre, 1),
        constructor=Op.REVERT(0, 0),
        error=TransactionException.TYPE_6_INVALID_FRAME_EXECUTION,
    )

    mempool_test(
        pre=pre,
        tx=tx,
        broadcast=False,
        rules=[MempoolRule.DEPLOY_INSTALLS_CODE],
    )


@pytest.mark.parametrize(
    "shape",
    [
        "two_deploy_frames",
        "deploy_flags",
        "deploy_in_verify_mode",
        "deploy_after_verify",
    ],
)
@with_all_schemes
def test_deploy_frame_shape(
    mempool_test: MempoolTestFiller, pre: Alloc, scheme: str, shape: str
) -> None:
    """
    Refuse a deployment whose `deploy` frame is not a single first
    `DEFAULT` frame with no flags after the proof frame.
    """
    owner = make_owner(scheme, pre, 1)
    initcode = wallet_initcode(wallet(owner))
    factory = pre.deploy_contract(code=FACTORY_CODE)
    sender = account_address(factory, initcode)
    pre.fund_address(sender, SENDER_BALANCE)
    deploy = deploy_frame(factory, deployment_data(initcode))
    error: TransactionException | None
    rules = [MempoolRule.PREFIX_SHAPE]
    if shape == "two_deploy_frames":
        # A `DEFAULT` frame with no flags is a `deploy` frame. The second
        # one calls a contract that only stops, so it runs no banned
        # opcode, writes nothing, and keeps the prefix within both caps,
        # but it installs no code at `tx.sender`.
        frames = [
            deploy,
            Frame.default(
                target=pre.deploy_contract(code=Op.STOP),
                gas_limit=10_000,
                state_gas_limit=0,
            ),
            self_verify_frame(),
        ]
        error = None
        rules += [MempoolRule.DEPLOY_INSTALLS_CODE]
    elif shape == "deploy_flags":
        # A frame with flags is no `deploy` frame, so its `CREATE2` and
        # the code it installs at `tx.sender` are not exempt.
        frames = [
            deploy_frame(
                factory,
                deployment_data(initcode),
                flags=Spec.APPROVE_PAYMENT,
            ),
            self_verify_frame(),
        ]
        error = None
        rules += [MempoolRule.BANNED_OPCODE, MempoolRule.STATE_WRITE]
    elif shape == "deploy_in_verify_mode":
        # A `VERIFY` frame cannot create, and the factory never approves.
        frames = [
            Frame.verify(
                target=factory,
                data=deployment_data(initcode),
                flags=Spec.APPROVE_NONE,
            ),
            self_verify_frame(),
        ]
        error = TransactionException.TYPE_6_INVALID_FRAME_EXECUTION
    elif shape == "deploy_after_verify":
        # The sender has no code yet, so its default code finds no
        # `SECP256K1_VERIFIER` claim keyed by the sender's address.
        frames = [self_verify_frame(), deploy]
        error = TransactionException.TYPE_6_INVALID_FRAME_EXECUTION
    else:
        raise ValueError(f"unknown shape: {shape}")
    tx = Transaction(
        sender=sender,
        frames=[owner.proof(), *frames, user_op(pre)],
        error=error,
    )

    mempool_test(
        pre=pre,
        tx=tx,
        broadcast=False,
        rules=rules,
    )


@pytest.mark.parametrize(
    "gas_read,broadcast",
    [
        pytest.param(None, True, id="no_read"),
        pytest.param("verifier", True, id="gas_popped_in_verifier"),
        pytest.param("wallet", False, id="gas_popped_in_wallet"),
    ],
)
def test_contract_verifier_gas_read(
    mempool_test: MempoolTestFiller,
    pre: Alloc,
    gas_read: str | None,
    broadcast: bool,
) -> None:
    """
    Admit a deployment whose owner proves with a contract verifier that
    reads `GAS` other than to pass it to its `ecrecover` call, since a
    `proof` frame's gas depends only on the transaction, and refuse the
    same read in the wallet's `VERIFY` frame.
    """
    owner = make_owner("contract", pre, 1)
    if gas_read == "verifier":
        owner = Owner(
            owner.signer,
            pre.deploy_contract(Op.POP(Op.GAS) + CONTRACT_VERIFIER_CODE),
        )
    check = claim_holds(owner, Op.TXPARAM(Spec.TXPARAM_SIG_HASH))
    if gas_read == "wallet":
        check = Op.POP(Op.GAS) + check
    _, tx = deploying_transaction(
        pre, owner, wallet_code=approving_code(check)
    )

    mempool_test(
        pre=pre,
        tx=tx,
        broadcast=broadcast,
        rules=[MempoolRule.BANNED_OPCODE],
    )
