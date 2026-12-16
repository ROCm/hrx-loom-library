# Workgroup budgets

`@schedule.workgroup_budget` sizes a grid-stride launch for the execution
units available to the deployment. A reported one-unit partition uses
exactly one unit's budget. A larger partition scales that budget by the
reported count. When the platform omits this optional property, the caller
supplies the number of workgroups to launch. All three choices specialize
before dispatch.

```loom
%units = target.execution.unit.count : index
%per_unit = index.constant 4 : index
%portable = index.constant 512 : index
%limit = template.apply<@schedule.workgroup_budget>(%units, %per_unit, %portable) pure : (index, index, index) -> (index)
%workers = index.min %rows, %limit : index
```

Pass the deployment query or a capped version of it. The cap can express a
saturation point for a particular kernel. Its unresolved range must still
include one unit. The portable argument is measured in workgroups and has
no effect on the target's reported hardware properties. The kernel owns the
grid axes, the useful amount of work, and the loop stride.

`@schedule_grid_2d(rows, columns, budget)` returns the physical row and column
counts for a two-dimensional grid. It fills rows first, then divides the
remaining parallelism among columns. A zero logical dimension disables the
launch. Each workgroup can use the two physical counts as loop strides.
