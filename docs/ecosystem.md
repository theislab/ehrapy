# Ecosystem

ehrapy focuses on reusable building blocks for exploratory analysis of heterogeneous epidemiology and electronic health record data. More specialized workflows are developed as ecosystem packages and repositories. We list them here, but they are developed and maintained by their own authors, not necessarily by the ehrapy team.

## Drug Screening

[`drugscreenpy`](https://github.com/xushenbo/drugscreenpy) provides a dedicated home for high-throughput drug safety screening workflows, including exposure episode construction, self-controlled cohort analyses, grouped screening across drug hierarchy levels, indication mapping, post-processing, and optional LLM-assisted review.

Keeping this workflow in a separate package makes the functions easier to discover as a coherent workflow, allows ehrapy to remain focused on foundational EHR analysis, and gives the workflow its own documentation and step-by-step tutorials.

The ecosystem package documentation hosts the detailed usage guide and step-by-step notebooks for the workflow.
