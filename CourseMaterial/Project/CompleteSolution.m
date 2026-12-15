% Each solution is called once per day t and per k, with p (Python: dict, MATLAB: struct):
%     p.waterflow, p.temp, p.nbd   days 1 .. t-k (day 1 = 1 Jan 1988); numpy array / column vector
%     p.k                          15 or 30
%     p.t                          the day to predict
% Return: solutionA the water flow on day t; solutionB and solutionC [waterflow, temp, nbd].
% Metric per prediction: your MSE / the MSE of the naive predictor y(t-k), averaged over the three test
% periods (1 = as good as naive, lower is better).
% 
% Python:
% 
% def solutionA(p):
%     return p['waterflow'][-1]
% 
% 
% def solutionB(p):
%     return [p['waterflow'][-1], p['temp'][-1], p['nbd'][-1]]
% 
% 
% state = {'days': 0}  # variables kept between days (calls)
% 
% 
% def solutionC(p):
%     for d in range(state['days'], len(p['waterflow'])):  # only the days that are new since the last call
%         state['x'] = [p['waterflow'][d], p['temp'][d], p['nbd'][d]]  # e.g. a Kalman filter update
%     state['days'] = len(p['waterflow'])
%     return state['x']
% 
% MATLAB:
% 
% function y = solutionA(p)
%     y = p.waterflow(end);
% end
% 
% function y = solutionB(p)
%     y = [p.waterflow(end), p.temp(end), p.nbd(end)];
% end
% 
% function y = solutionC(p)
%     persistent days x  % variables kept between days (calls)
%     if isempty(days), days = 0; end
%     for d = days + 1:numel(p.waterflow)  % only the days that are new since the last call
%         x = [p.waterflow(d), p.temp(d), p.nbd(d)];  % e.g. a Kalman filter update
%     end
%     days = numel(p.waterflow);
%     y = x;
% end

%% A

function y = solutionA(p)
    A = [1	-1.01662066633358	0	0	0	0.0297255750123689	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	0	-0.000854850104523785];
    C = [1	0	0	0.168340566478247	0	0.170459305705019];
    
    p.waterflow = aaPredict(p.waterflow, C,A,p.k);

    y = p.waterflow(end);
end

%% B
function y = solutionB(p)
    y = [p.waterflow(end), p.temp(end), p.nbd(end)];
end


%% C
function y = solutionC(p)
    persistent days x  % variables kept between days (calls)
    if isempty(days), days = 0; end
    for d = days + 1:numel(p.waterflow)  % only the days that are new since the last call
        x = [p.waterflow(d), p.temp(d), p.nbd(d)];  % e.g. a Kalman filter update
    end
    days = numel(p.waterflow);
    y = x;
end


%% FUNCTIONS
function [y_hat Fk Gk] = aaPredict(y, C, A, k)
%AAPREDICT Summary of this function goes here
%   Detailed explanation goes here
[Fk Gk] = polydivision(C, A, k);

y_hat = filter(Gk,C,y);

end



