**QuestionName:** *Koko Banana Eating*  

---

### Problem Summary
Given an array `piles` where `piles[i]` is the number of bananas in the *i‑th* pile and an integer `h` (the number of hours before the guards return), Koko chooses a constant eating speed `k` (bananas per hour).  
In each hour she picks any pile and eats up to `k` bananas from that pile (if the pile has fewer than `k`, she finishes the pile).  
Find the **minimum integer `k`** that allows Koko to finish all bananas within `h` hours.

The classic solution uses binary search on the answer because the required hours is a monotonic decreasing function of `k`.

---

### Algorithm (Binary Search)

1. **Search Space**  
   * Minimum possible speed: `1` banana per hour.  
   * Maximum possible speed: `max(piles)` (eating the biggest pile in one hour is always enough).

2. **Feasibility Test** – `can_finish(k)`  
   For a candidate speed `k`, compute the total hours needed:
   ```python
   hours = sum( (pile + k - 1) // k for pile in piles )
   ```
   (the ceiling division gives the number of whole hours needed for each pile).  
   If `hours <= h`, the speed `k` is sufficient.

3. **Binary Search Loop**  
   While `low < high`:
   * `mid = (low + high) // 2`
   * If `can_finish(mid)` → we can try a smaller speed (`high = mid`).
   * Else → need a larger speed (`low = mid + 1`).

4. When the loop ends, `low` (or `high`) is the smallest feasible `k`.

The algorithm runs in `O(n log m)` time where `n = len(piles)` and `m = max(piles)`, and uses `O(1)` extra space.

---

### Reference Implementation (Python 3)

```python
from typing import List

def min_eating_speed(piles: List[int], h: int) -> int:
    """
    Returns the minimum integer k (bananas per hour) such that Koko can eat
    all bananas in at most h hours.
    """
    if not piles:
        return 0  # no bananas → speed 0 (problem constraints normally avoid this)

    # Helper: can Koko finish with speed k?
    def can_finish(k: int) -> bool:
        # total hours needed with speed k (ceil division for each pile)
        hours = 0
        for pile in piles:
            # (pile + k - 1) // k is equivalent to math.ceil(pile / k) but faster
            hours += (pile + k - 1) // k
            if hours > h:          # early exit – already too many hours
                return False
        return True

    low, high = 1, max(piles)      # inclusive bounds

    while low < high:
        mid = (low + high) // 2
        if can_finish(mid):
            high = mid              # mid works, try smaller
        else:
            low = mid + 1           # mid too slow, need larger speed

    return low                     # low == high is the minimal feasible k


# ----------------------------------------------------------------------
# Example usage (can be removed when submitting to an online judge)
if __name__ == "__main__":
    # Example 1
    piles1 = [3, 6, 7, 11]
    h1 = 8
    print(min_eating_speed(piles1, h1))   # Expected output: 4

    # Example 2
    piles2 = [30, 11, 23, 4, 20]
    h2 = 5
    print(min_eating_speed(piles2, h2))   # Expected output: 30

    # Example 3
    piles3 = [30, 11, 23, 4, 20]
    h3 = 6
    print(min_eating_speed(piles3, h3))   # Expected output: 23
```

**Explanation of the Code**

* `can_finish(k)` computes the total hours required if Koko eats at speed `k`.  
  *The expression `(pile + k - 1) // k` is a fast integer‑only way to compute `ceil(pile / k)`.*  
* The binary search narrows the interval `[low, high]` until it converges on the smallest `k` that satisfies the condition.*  
* Early termination inside `can_finish` avoids unnecessary work when the hour count already exceeds `h`.

The solution meets the required efficiency (`O(n log max(piles))`) and correctness for all valid inputs.