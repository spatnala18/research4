#!/bin/bash

echo "Checking test status..."
echo ""

# Check if test is running
if ps aux | grep -q "test_gpu2_contention.py" | grep -v grep; then
    echo "✓ Test is running"
    ps aux | grep "test_gpu2_contention" | grep -v grep | awk '{print "  PID: "$2", CPU: "$3"%, Runtime: "$10}'
else
    echo "✗ Test is not running"
fi

echo ""
echo "Generated files:"
echo ""

# Check for plots
echo "Plots:"
ls -lth plots/gpu2_*.png 2>/dev/null | head -3

echo ""
echo "Metrics:"
ls -lth metrics/gpu2_*.csv metrics/gpu2_*.json 2>/dev/null | head -5

echo ""
