function data = aaFilt(C,A,y)
%AAFILTER filter + cut maxLag first datapoints
data = aaFilter(C, A, y, length(A)-1);
end
