# API

In addition to its own functionality, RegularizedMixedModels.jl implements
support for the `StatsAPI.StatisticalModel` and `StatsAPI.RegressionModel`
API, generally with the same semantics as MixedModels.jl.

## Types

```@autodocs
Modules = [RegularizedMixedModels]
Order   = [:type]
```

## Exported Functions

```@autodocs
Modules = [RegularizedMixedModels]
Private = false
Order   = [:function]
```

## Non-Exported Functions

Note that unless discussed elsewhere in the online documentation,
non-exported functions should be considered implementation details.

```@autodocs
Modules = [RegularizedMixedModels]
Public  = false
Order   = [:function]
Filter = f -> !startswith(string(f), "_")
```
