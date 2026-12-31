"""Convenience type aliases for jaxtyping scalar annotations."""

from jaxtyping import Array, ArrayLike, Float, Real

type FloatScalar = Float[Array, ""]
type FloatLike = float | Float[Array, ""]
type RealScalarLike = Real[ArrayLike, ""]
