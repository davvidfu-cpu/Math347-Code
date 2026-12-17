function t = timeToReach(a, e, goal)

spot = find(e < goal, 1);
if isempty(spot)
    t = Inf;
else
    t = a(spot);
end
end
