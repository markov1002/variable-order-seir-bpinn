def rhs(states, beta, sigma, gamma, stack):
    s, e, i = states[..., 0], states[..., 1], states[..., 2]
    exposure = beta * s * i
    onset = sigma * e
    removal = gamma * i
    return stack((-exposure, exposure - onset, onset - removal, removal), -1)
