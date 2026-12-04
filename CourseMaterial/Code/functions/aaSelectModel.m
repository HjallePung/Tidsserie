function [mdl, historyTable, finalInfo, e_hat] = ...
    aaSelectModel(data, highestOrder, maxIterations, ...
                  tolerance, showPlots)

    % Default settings
    if nargin < 2, highestOrder = 60; end
    if nargin < 3, maxIterations = 50; end
    if nargin < 4, tolerance = 1e-5; end
    if nargin < 5, showPlots = true; end

    data = data(:);

    % Initialize optimization
    mdl = [];
    iterations = 0;

    history = zeros(maxIterations, 6);
    operationHistory = strings(maxIterations, 1);

    fprintf('\n========== MODEL SELECTION ==========\n\n');

    % =========================================================
    % Model optimization
    % =========================================================

    for iteration = 1:maxIterations

        % Generate candidate models
        [mdlAR, ~, infoAR, currentInfo] = ...
            aaGrowModel(data, true, highestOrder, mdl);

        [mdlMA, ~, infoMA] = ...
            aaGrowModel(data, false, highestOrder, mdl);

        [mdlPopAR, ~, infoPopAR] = ...
            aaPopModel(data, true, highestOrder, mdl);

        [mdlPopMA, ~, infoPopMA] = ...
            aaPopModel(data, false, highestOrder, mdl);

        % Collect candidates
        models = {mdlAR, mdlMA, mdlPopAR, mdlPopMA};
        infos = {infoAR, infoMA, infoPopAR, infoPopMA};

        objectives = [ ...
            infoAR.objective, ...
            infoMA.objective, ...
            infoPopAR.objective, ...
            infoPopMA.objective];

        % Find best candidate
        [bestObjective, idx] = min(objectives);

        % Stop if no improvement is found
        if ~isfinite(bestObjective) || ...
                bestObjective >= currentInfo.objective - tolerance

            fprintf('\nNo further improvement found.\n');
            break

        end

        % Accept candidate
        mdl = models{idx};
        info = infos{idx};

        iterations = iterations + 1;

        % Identify accepted modification
        switch idx

            case 1
                operation = sprintf('Add a%d', info.addedLag);

            case 2
                operation = sprintf('Add c%d', info.addedLag);

            case 3
                operation = sprintf('Pop a%d', info.removedLag);

            case 4
                operation = sprintf('Pop c%d', info.removedLag);

        end

        % Store history
        history(iterations,:) = [ ...
            iterations, ...
            info.objective, ...
            info.BIC, ...
            info.variance, ...
            info.whiteness, ...
            info.nParameters];

        operationHistory(iterations) = string(operation);

        % Display progress
        fprintf(['Iteration %2d | %-8s | J: %8.4f | ' ...
                 'BIC: %8.2f | Var: %.4f | ' ...
                 'Whiteness: %.4f | Parameters: %d\n'], ...
                 iterations, ...
                 operation, ...
                 info.objective, ...
                 info.BIC, ...
                 info.variance, ...
                 info.whiteness, ...
                 info.nParameters);

    end

    if iterations == maxIterations
        fprintf('\nMaximum number of iterations reached.\n');
    end

    % =========================================================
    % Final model evaluation
    % =========================================================

    [~, ~, ~, finalInfo] = ...
        aaGrowModel(data, [], highestOrder, mdl);

    fprintf('\n========== FINAL MODEL ==========\n');

    if ~isempty(mdl)

        present(mdl);

        % Calculate residuals
        e_hat = filter(mdl.A, mdl.C, data);

    else

        fprintf('No improvement over the white noise model.\n');

        e_hat = data;

    end

    % Remove initial transient
    e_hat = e_hat(highestOrder+1:end);

    % Display final model statistics
    fprintf('\nObjective:        %.4f\n', finalInfo.objective);
    fprintf('BIC:              %.4f\n', finalInfo.BIC);
    fprintf('Variance:         %.4f\n', finalInfo.variance);
    fprintf('Whiteness score:  %.4f\n', finalInfo.whiteness);
    fprintf('Free parameters:  %d\n', finalInfo.nParameters);
    fprintf('White residuals:  %d\n', finalInfo.white);

    % =========================================================
    % Create history table
    % =========================================================

    history = history(1:iterations,:);
    operationHistory = operationHistory(1:iterations);

    historyTable = table( ...
        history(:,1), ...
        operationHistory, ...
        history(:,2), ...
        history(:,3), ...
        history(:,4), ...
        history(:,5), ...
        history(:,6), ...
        'VariableNames', { ...
            'Iteration', ...
            'Operation', ...
            'Objective', ...
            'BIC', ...
            'Variance', ...
            'Whiteness', ...
            'Parameters'});

    % =========================================================
    % Plot optimization history
    % =========================================================

    if showPlots && iterations > 0
        plotHistory(historyTable);
    end

end


% =============================================================
% Internal plotting function
% =============================================================

function plotHistory(T)

    figure('Name', 'Model Selection');

    tiledlayout(2, 2, ...
        'TileSpacing', 'compact', ...
        'Padding', 'compact');

    nexttile;
    plot(T.Iteration, T.Objective, '-o');
    xlabel('Iteration');
    ylabel('Objective');
    title('Objective convergence');
    grid on;

    nexttile;
    plot(T.Iteration, T.Variance, '-o');
    xlabel('Iteration');
    ylabel('Residual variance');
    title('Prediction error');
    grid on;

    nexttile;
    plot(T.Iteration, T.Whiteness, '-o');
    hold on;
    yline(0.5, '--r', 'Whiteness threshold');
    xlabel('Iteration');
    ylabel('Whiteness score');
    title('Residual whiteness');
    ylim([0 1]);
    grid on;

    nexttile;
    stairs(T.Iteration, T.Parameters, '-o');
    xlabel('Iteration');
    ylabel('Free parameters');
    title('Model complexity');
    grid on;

    sgtitle('Automatic ARMA Model Selection');

end